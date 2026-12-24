import argparse
import contextlib
import io
import json
import subprocess
import sys
import tempfile
import unittest
from unittest import mock
from pathlib import Path
import toolpick


class TestToolPick(unittest.TestCase):
    def test_tokenize_english_and_japanese(self):
        toks = toolpick.tokenize("addPullRequest_reviewComment 日本語テスト")
        self.assertIn("pull", toks)
        self.assertIn("request", toks)
        self.assertIn("review", toks)
        self.assertIn("日本", toks)
        self.assertIn("本語", toks)

    def test_bm25_ranks_exact_match_first(self):
        tools = [
            {"name": "get_file_blame", "title": "File Blame", "description": "Get git blame info per line"},
            {"name": "list_releases", "title": "Releases", "description": "List releases in a repository"},
            {"name": "merge_pull_request", "title": "Merge PR", "description": "Merge a pull request"},
        ]
        idx = toolpick.BM25Index(tools)
        res = idx.search("git blame per line", top_k=2)
        self.assertEqual(res[0][0]["name"], "get_file_blame")

    def test_parse_tool_choice(self):
        valid = {"add_issue_comment", "get_job_logs"}
        self.assertEqual(toolpick.parse_tool_choice('{"tool": "add_issue_comment"}', valid), "add_issue_comment")
        self.assertEqual(toolpick.parse_tool_choice('{"tool": "none"}', valid), "none")
        self.assertEqual(toolpick.parse_tool_choice("I choose get_job_logs", valid), "get_job_logs")

    def test_judge_trial_categories(self):
        cands = ["a", "b", "c"]
        self.assertEqual(toolpick.judge_trial("a", "a", cands, True)["outcome"], "correct")
        self.assertEqual(toolpick.judge_trial("b", "a", cands, True)["outcome"], "wrong_tool")
        miss_wrong = toolpick.judge_trial("b", "z", cands, True)
        self.assertEqual(miss_wrong["outcome"], "missed_by_search")
        self.assertTrue(miss_wrong["silent_wrong_on_miss"])
        miss_none = toolpick.judge_trial("none", "z", cands, True)
        self.assertEqual(miss_none["outcome"], "missed_by_search")
        self.assertFalse(miss_none["silent_wrong_on_miss"])
        self.assertEqual(toolpick.judge_trial("none", "a", cands, False)["outcome"], "none_or_invalid")

    def test_real_dataset_integrity(self):
        meta, tools = toolpick.load_tools(toolpick.DEFAULT_TOOLS)
        self.assertEqual(len(tools), 158)
        tasks = json.loads(toolpick.DEFAULT_TASKS.read_text(encoding="utf-8"))["tasks"]
        self.assertEqual(len(tasks), 24)
        names = {t["name"] for t in tools}
        for task in tasks:
            self.assertIn(task["expected_tool"], names)
            for d in task["hard_distractors"]:
                self.assertIn(d, names)

    def test_find_collisions_runs(self):
        _, tools = toolpick.load_tools(toolpick.DEFAULT_TOOLS)
        cols = toolpick.find_collisions(tools, top_n=5)
        self.assertGreater(len(cols), 0)
        self.assertGreaterEqual(cols[0]["jaccard"], 0.35)


class TestSearchRegression(unittest.TestCase):
    BEFORE = [
        {"name": "close_ticket", "description": "Close a support ticket"},
        {"name": "archive_ticket", "description": "Archive an old support ticket"},
        {"name": "send_mail", "description": "Send an email message"},
    ]

    def compare(self, after, tasks, top_k=1):
        return toolpick.compare_search(self.BEFORE, after, tasks, toolpick.BM25Index, top_k)

    def test_compare_accepts_an_mcp_tools_list_response(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            for version, parameter in (("old", "trackingCode"), ("new", "parcelId")):
                response = {
                    "jsonrpc": "2.0",
                    "id": 1,
                    "result": {"tools": [{
                        "name": "find_shipment",
                        "description": "Look up a parcel.",
                        "inputSchema": {"type": "object", "properties": {parameter: {"type": "string"}}},
                    }]},
                }
                (folder / f"{version}.json").write_text(json.dumps(response), encoding="utf-8-sig")
            tasks = folder / "requests.tsv"
            tasks.write_text("find_shipment\ttracking code\n", encoding="utf-8")
            result = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(Path(toolpick.__file__)), "compare",
                 "--before", str(folder / "old.json"), "--after", str(folder / "new.json"),
                 "--tasks", str(tasks)],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(result.returncode, 2, result.stderr)
        self.assertIn("1/1 -> 0/1", result.stdout)
        self.assertIn("rank 1 -> none", result.stdout)

    def test_unmatched_tools_are_not_returned(self):
        idx = toolpick.BM25Index(self.BEFORE)
        self.assertEqual(idx.search("天気を教えて", top_k=5), [])
        self.assertEqual([t["name"] for t, _ in idx.search("email", top_k=5)], ["send_mail"])

    def test_compare_reports_a_neighbour_that_was_lost(self):
        after = toolpick.apply_rewrites(self.BEFORE, {"archive_ticket": "Close ticket: close, close, close, close, close"})
        tasks = [{"id": "a", "lang": "en", "prompt": "please close it", "expected_tool": "close_ticket"}]
        self.assertEqual(self.compare(self.BEFORE, tasks)[0]["state"], "kept")
        self.assertEqual(self.compare(after, tasks)[0]["state"], "lost")

    def test_compare_reports_gained_and_missing(self):
        after = toolpick.apply_rewrites(self.BEFORE, {"send_mail": "Send an email or letter"})
        tasks = [
            {"id": "a", "lang": "en", "prompt": "write a letter", "expected_tool": "send_mail"},
            {"id": "b", "lang": "en", "prompt": "phone them", "expected_tool": "send_mail"},
        ]
        self.assertEqual([r["state"] for r in self.compare(after, tasks)], ["gained", "missing"])

    def test_copied_terms_flags_a_description_written_from_the_request(self):
        tasks = [{"id": "a", "lang": "en", "prompt": "post quarterly newsletter", "expected_tool": "send_mail"}]
        copied = toolpick.apply_rewrites(self.BEFORE, {"send_mail": "Post quarterly newsletter"})
        self.assertEqual(toolpick.copied_terms(self.BEFORE, copied, tasks)[0]["share_of_request"], 1.0)
        self.assertEqual(toolpick.copied_terms(self.BEFORE, self.BEFORE, tasks), [])

    def test_bench_runs_on_requests_without_optional_fields(self):
        seen = []

        def fake_pick(model, prompt, cands, base_url=""):
            seen.append(len(cands))
            name = cands[0]["name"] if cands else "none"
            return {"raw_response": json.dumps({"tool": name}), "prompt_tokens": 1, "eval_tokens": 1,
                    "latency_ms": 1, "num_ctx": 4096}

        with tempfile.TemporaryDirectory() as d, mock.patch.object(toolpick, "call_ollama_pick", fake_pick), \
                contextlib.redirect_stdout(io.StringIO()):
            d = Path(d)
            (d / "tools.json").write_text(json.dumps(self.BEFORE), encoding="utf-8")
            (d / "req.tsv").write_text("send_mail\temail them\nsend_mail\t天気\n", encoding="utf-8")
            toolpick.cmd_bench(argparse.Namespace(
                tools=str(d / "tools.json"), tasks=str(d / "req.tsv"), models="m", modes="bm25_top5_158,full_15",
                embed_model="", rewrites="", out_trials=str(d / "t.jsonl"), out_results=str(d / "r.json")))
            rows = [json.loads(x) for x in (d / "t.jsonl").read_text(encoding="utf-8").splitlines()]
        self.assertEqual(seen, [1, 0, 3, 3])
        self.assertEqual([r["outcome"] for r in rows[:2]], ["correct", "missed_by_search"])

    def test_load_tasks_from_plain_lines(self):
        with tempfile.TemporaryDirectory() as d:
            p = Path(d) / "requests.tsv"
            p.write_text("# comment\nsend_mail\tメールを送って\nclose_ticket\tclose it\n", encoding="utf-8")
            tasks = toolpick.load_tasks(p)
            self.assertEqual([(t["expected_tool"], t["lang"]) for t in tasks], [("send_mail", "ja"), ("close_ticket", "en")])
            p.write_text("send_mail no tab here\n", encoding="utf-8")
            with self.assertRaises(ValueError):
                toolpick.load_tasks(p)

    def test_index_includes_parameter_descriptions_without_name_doubling(self):
        tools = [
            {
                "name": "fetch_record",
                "description": "Fetch a record.",
                "inputSchema": {
                    "type": "object",
                    "properties": {"q": {"type": "string", "description": "Filter by invoice checksum"}},
                },
            },
            {"name": "list_records", "description": "List all records."},
        ]
        idx_text = toolpick.tool_index_text(tools[0])
        self.assertEqual(toolpick.tokenize(idx_text).count("fetch"), 2)  # once from name, once from description
        idx = toolpick.BM25Index(tools)
        res = idx.search("invoice checksum", top_k=2)
        self.assertEqual([t["name"] for t, _ in res], ["fetch_record"])

    def test_compare_replays_recorded_agent_queries_and_flags_regression(self):
        with tempfile.TemporaryDirectory() as tmp:
            d = Path(tmp)
            before = [
                {"name": "add_issue_comment", "description": "Add a comment to an issue or pull request."},
                {"name": "add_pr_review", "description": "Add a review comment to a pull request."},
            ]
            after = [
                {
                    "name": "add_issue_comment",
                    "description": "Add a comment to an issue or pull request. "
                    + " ".join(["extra"] * 40),
                },
                before[1],
            ]
            (d / "before.json").write_text(json.dumps({"tools": before}), encoding="utf-8")
            (d / "after.json").write_text(json.dumps({"tools": after}), encoding="utf-8")
            (d / "tasks.json").write_text(json.dumps([
                {"id": "Q1", "lang": "ja", "expected_tool": "add_issue_comment", "prompt": "PRにコメントして"},
            ]), encoding="utf-8")
            (d / "queries.json").write_text(json.dumps({"queries": {"m1": {"Q1": "add comment pull request"}}}), encoding="utf-8")
            res = subprocess.run(
                [sys.executable, "-I", "-X", "utf8", str(Path(toolpick.__file__)), "compare",
                 "--before", str(d / "before.json"), "--after", str(d / "after.json"),
                 "--tasks", str(d / "tasks.json"), "--queries", str(d / "queries.json"),
                 "--queries-model", "m1", "--top-k", "1"],
                capture_output=True, text=True, check=False,
            )
        self.assertEqual(res.returncode, 2, res.stderr)
        self.assertIn("1/1 -> 0/1", res.stdout)
        self.assertIn("recorded queries (m1)", res.stdout)

    def test_compare_with_query_model_uses_generated_query(self):
        with tempfile.TemporaryDirectory() as tmp, mock.patch.object(
            toolpick, "generate_agent_query", return_value="send email message"
        ) as m_gen:
            d = Path(tmp)
            (d / "b.json").write_text(json.dumps({"tools": self.BEFORE}), encoding="utf-8")
            (d / "t.tsv").write_text("send_mail\tメールを送って\n", encoding="utf-8")
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                toolpick.cmd_compare(argparse.Namespace(
                    before=str(d / "b.json"), after=str(d / "b.json"), rewrites="",
                    tasks=str(d / "t.tsv"), queries="", queries_model="",
                    query_model="fake-model", english_hint=True,
                    mode="bm25", embed_model="", top_k=1, max_lost=0,
                ))
            m_gen.assert_called_once_with("fake-model", "メールを送って", english_hint=True)
            self.assertIn("1/1 -> 1/1", buf.getvalue())

    def test_agent_measurement_datasets_integrity(self):
        a24 = json.loads(toolpick.DEFAULT_AGENT_24.read_text(encoding="utf-8"))
        a192 = json.loads(toolpick.DEFAULT_AGENT_192.read_text(encoding="utf-8"))
        self.assertEqual(len(a24["frontier_queries"]["opus-5.6"]), 24)
        self.assertEqual(len(a24["frontier_queries"]["gpt-6.2-sol"]), 24)
        self.assertEqual(len(a192["queries"]["opus-5.6"]), 192)
        self.assertEqual(len(a192["queries"]["gpt-6.2-sol"]), 192)
        self.assertEqual(a192["bm25_summary"]["opus-5.6"]["totals"]["official"], 183)
        self.assertEqual(a192["bm25_summary"]["opus-5.6"]["totals"]["en_ja"], 182)


class TestPairedReplay(unittest.TestCase):
    def replay(self, *extra):
        result = subprocess.run(
            [sys.executable, "-I", "-X", "utf8", str(Path(toolpick.__file__)), "compare",
             "--tasks", "data/tasks_heldout.json", "--queries", "data/agent_heldout_192.json",
             "--queries-model", "opus-5.6", "--rewrites", "data/rewrites.json", *extra],
            cwd=toolpick.ROOT, capture_output=True, encoding="utf-8")
        return result.returncode, result.stdout + result.stderr

    def test_origin_of_each_loss(self):
        for args, totals, first, rank in [
            ([], "183/192 -> 182/192", "H036", "5 -> 6"),
            (["--baseline-rewrites", "data/rewrites_en.json"], "184/192 -> 182/192", "H125", "5 -> 10"),
        ]:
            code, text = self.replay(*args)
            self.assertEqual(code, 2, text)
            self.assertIn(totals, text)
            self.assertIn("LOST (found before, not after): 2", text)
            self.assertIn(first + "  add_issue_comment  rank " + rank, text)
            self.assertIn("H142  add_issue_comment  rank 5 -> 6", text)

    def test_real_catalogs(self):
        for setting, expected, totals in [
            ("default", 0, "93/96 -> 93/96"),
            ("granular", 2, "106/108 -> 105/108"),
        ]:
            args = ["--before", f"data/github_2.4.2_{setting}.json",
                    "--baseline-rewrites", "data/rewrites_en.json"]
            self.assertIn("Expected tools not found", self.replay(*args)[1])
            code, text = self.replay(*args, "--present-only")
            self.assertEqual(code, expected, text)
            self.assertIn(totals, text)
            if expected:
                self.assertIn("H125  add_issue_comment  rank 2 -> 6", text)


if __name__ == "__main__":
    unittest.main()
