import json
import unittest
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


if __name__ == "__main__":
    unittest.main()
