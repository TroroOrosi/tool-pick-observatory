#!/usr/bin/env python3
"""Tool Pick Observatory CLI (standard-library only).

Measure and regression-test how AI models pick MCP tools under:
  - Compact Full Schema (15 tools) vs Medium Full Schema (60 tools)
  - Deferred Loading via Lexical Tool Search (BM25 top-k from 158 tools)
  - Deferred Loading via Multilingual Embedding Tool Search (bge-m3 top-k from 158 tools)
  - Description Rewrite Interventions (Before vs After)

Commands:
  python -I toolpick.py inspect [tools.json]
  python -I toolpick.py search-audit [--tools ...] [--tasks ...] [--mode bm25|embed] [--top-k 5] [--fail-under 0.0]
  python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv [--mode bm25|embed]
  python -I toolpick.py bench [--tools ...] [--tasks ...] [--models gemma4:e4b-it-qat,qwen2.5:latest] [--rewrites ...]
  python -I toolpick.py build
"""
import argparse
import hashlib
import json
import math
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent
DEFAULT_TOOLS = ROOT / "data" / "github_mcp_158.json"
DEFAULT_TASKS = ROOT / "data" / "tasks.json"
DEFAULT_TRIALS = ROOT / "data" / "trials.jsonl"
DEFAULT_RESULTS = ROOT / "data" / "results.json"
DEFAULT_REWRITES = ROOT / "data" / "rewrites.json"
DEFAULT_REWRITES_EN = ROOT / "data" / "rewrites_en.json"
DEFAULT_HELDOUT = ROOT / "data" / "tasks_heldout.json"
DEFAULT_EMBED_HELDOUT = ROOT / "data" / "embed_heldout.json"
DEFAULT_HTML = ROOT / "docs" / "index.html"
OLLAMA_URL = "http://127.0.0.1:11434"

STOPWORDS = {
    "a", "an", "the", "of", "to", "in", "on", "for", "with", "by", "or", "and",
    "is", "are", "be", "this", "that", "from", "at", "as", "it", "if", "not",
    "can", "will", "use", "only", "when", "all", "any", "into", "about", "specific",
}


def tokenize(text: str) -> list[str]:
    """Tokenize English identifiers/words (splitting snake_case & camelCase) and Japanese bigrams."""
    if not text:
        return []
    # Split camelCase before lowercasing
    split_camel = re.sub(r"([a-z])([A-Z])", r"\1 \2", text)
    ascii_words = re.findall(r"[A-Za-z0-9]+", split_camel.lower())
    tokens = [w for w in ascii_words if len(w) > 1 and w not in STOPWORDS]
    # Add Japanese character bigrams for lexical matching on CJK queries/descriptions
    cjk_runs = re.findall(r"[\u3040-\u30ff\u4e00-\u9fff]+", text)
    for run in cjk_runs:
        if len(run) == 1:
            tokens.append(run)
        else:
            for i in range(len(run) - 1):
                tokens.append(run[i : i + 2])
    return tokens


def tool_index_text(tool: dict) -> str:
    """Text indexed by Tool Search (name, title, description, parameter names & enum values)."""
    parts = [
        tool.get("name", ""),
        tool.get("name", "").replace("_", " "),
        tool.get("title", ""),
        tool.get("description", ""),
    ]
    params = tool.get("parameters") or (tool.get("inputSchema") or {}).get("properties") or {}
    for pk, pv in params.items():
        parts.append(pk)
        if isinstance(pv, dict):
            if pv.get("enum"):
                parts.append(" ".join(str(x) for x in pv["enum"]))
    return " ".join(p for p in parts if p)


def compact_tool_card(tool: dict) -> str:
    """Compact schema line passed to the model (keeps name, title, description, and key params)."""
    params = tool.get("parameters") or (tool.get("inputSchema") or {}).get("properties") or {}
    req = set(tool.get("required") or (tool.get("inputSchema") or {}).get("required") or [])
    p_list = []
    for pk, pv in list(params.items())[:10]:
        t = pv.get("type", "") if isinstance(pv, dict) else ""
        mark = "*" if pk in req else ""
        enum_s = ""
        if isinstance(pv, dict) and pv.get("enum"):
            vals = "|".join(str(v) for v in pv["enum"][:6])
            enum_s = f"[{vals}]"
        p_list.append(f"{pk}{mark}:{t}{enum_s}")
    desc = " ".join((tool.get("description") or "").split())
    if len(desc) > 260:
        desc = desc[:257] + "..."
    return f"- {tool['name']}({', '.join(p_list)}): {desc}"


def load_tools(path: Path) -> tuple[dict, list[dict]]:
    raw = json.loads(path.read_text(encoding="utf-8-sig"))
    if isinstance(raw, list):
        raw = {"source": {"file": str(path)}, "tools": raw}
    elif isinstance(raw, dict) and "tools" not in raw:
        result = raw.get("result")
        if isinstance(result, dict) and "tools" in result:
            raw = {"source": {"file": str(path)}, **result}
    if isinstance(raw, dict) and isinstance(raw.get("tools"), list):
        return raw, raw["tools"]
    raise ValueError(f"Expected an array, tools, or result.tools in {path}")


def load_tasks(path: Path) -> list[dict]:
    """Read requests with their expected tool.

    JSON: a list, or {"tasks": [...]}, of {"prompt", "expected_tool"} (id and lang are optional).
    Any other extension: one request per line, `expected_tool<TAB>request`; # starts a comment.
    """
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
        rows = raw["tasks"] if isinstance(raw, dict) else raw
    else:
        rows = []
        for no, line in enumerate(text.splitlines(), 1):
            if not line.strip() or line.startswith("#"):
                continue
            tool, sep, prompt = line.partition("\t")
            if not sep or not prompt.strip():
                raise ValueError(f"{path}:{no}: expected `tool_name<TAB>request`")
            rows.append({"expected_tool": tool.strip(), "prompt": prompt.strip()})
    out = []
    for i, row in enumerate(rows, 1):
        t = dict(row)
        t.setdefault("id", f"#{i}")
        t.setdefault("lang", "ja" if re.search(r"[\u3040-\u30ff\u4e00-\u9fff]", t["prompt"]) else "en")
        out.append(t)
    return out


def check_expected(tasks: list[dict], tools: list[dict], label: str) -> None:
    names = {t["name"] for t in tools}
    unknown = sorted({t["expected_tool"] for t in tasks} - names)
    if unknown:
        raise SystemExit(f"Expected tools not found in {label}: {', '.join(unknown)}")


class BM25Index:
    """Deterministic Okapi BM25 retriever over MCP tool definitions."""

    def __init__(self, tools: list[dict], k1: float = 1.5, b: float = 0.75):
        self.tools = tools
        self.k1 = k1
        self.b = b
        self.docs = [tokenize(tool_index_text(t)) for t in tools]
        self.doc_lens = [len(d) for d in self.docs]
        self.avgdl = (sum(self.doc_lens) / len(self.doc_lens)) if self.doc_lens else 1.0
        self.tfs = [Counter(d) for d in self.docs]
        df = Counter()
        for tf in self.tfs:
            for term in tf:
                df[term] += 1
        n = len(self.tools)
        self.idf = {term: math.log(1.0 + (n - freq + 0.5) / (freq + 0.5)) for term, freq in df.items()}

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        q_tokens = tokenize(query)
        scores = []
        for idx, tf in enumerate(self.tfs):
            dl = self.doc_lens[idx] or 1
            s = 0.0
            for term in q_tokens:
                if term not in tf:
                    continue
                f = tf[term]
                idf = self.idf.get(term, 0.0)
                s += idf * (f * (self.k1 + 1.0)) / (f + self.k1 * (1.0 - self.b + self.b * dl / self.avgdl))
            scores.append((s, idx))
        # A tool sharing no term with the query was not found. Padding the list with score-0 tools
        # would hand the model an alphabetical list of unrelated tools.
        scores = [x for x in scores if x[0] > 0]
        scores.sort(key=lambda x: (-x[0], self.tools[x[1]]["name"]))
        return [(self.tools[i], round(sc, 4)) for sc, i in scores[:top_k]]


def cosine_sim(a: list[float], b: list[float]) -> float:
    dot = sum(x * y for x, y in zip(a, b))
    na = math.sqrt(sum(x * x for x in a))
    nb = math.sqrt(sum(y * y for y in b))
    return (dot / (na * nb)) if na and nb else 0.0


def ollama_embed(texts: list[str], model: str = "bge-m3:latest", base_url: str = OLLAMA_URL) -> list[list[float]]:
    out = []
    batch_size = 32
    for i in range(0, len(texts), batch_size):
        chunk = texts[i : i + batch_size]
        payload = json.dumps({"model": model, "input": chunk}).encode("utf-8")
        req = urllib.request.Request(
            f"{base_url}/api/embed",
            data=payload,
            headers={"Content-Type": "application/json"},
        )
        with urllib.request.urlopen(req, timeout=120) as r:
            d = json.loads(r.read().decode("utf-8"))
        out.extend(d["embeddings"])
    return out


class EmbedIndex:
    """Multilingual embedding retriever via local Ollama (e.g., bge-m3:latest)."""

    def __init__(self, tools: list[dict], model: str = "bge-m3:latest", base_url: str = OLLAMA_URL):
        self.tools = tools
        self.model = model
        self.base_url = base_url
        texts = [tool_index_text(t) for t in tools]
        self.vecs = ollama_embed(texts, model=model, base_url=base_url)

    def search(self, query: str, top_k: int = 5) -> list[tuple[dict, float]]:
        qv = ollama_embed([query], model=self.model, base_url=self.base_url)[0]
        scores = [(cosine_sim(qv, v), idx) for idx, v in enumerate(self.vecs)]
        scores.sort(key=lambda x: (-x[0], self.tools[x[1]]["name"]))
        return [(self.tools[i], round(sc, 4)) for sc, i in scores[:top_k]]


def find_collisions(tools: list[dict], top_n: int = 12) -> list[dict]:
    """Detect pairs of tools with high lexical Jaccard overlap in name/title/description."""
    sets = []
    for t in tools:
        toks = set(tokenize(f"{t.get('name','')} {t.get('title','')} {t.get('description','')}"))
        sets.append(toks)
    pairs = []
    for i in range(len(tools)):
        for j in range(i + 1, len(tools)):
            a, b = sets[i], sets[j]
            if not a or not b:
                continue
            inter = a & b
            union = a | b
            sim = len(inter) / len(union)
            if sim >= 0.35:
                pairs.append({
                    "tool_a": tools[i]["name"],
                    "tool_b": tools[j]["name"],
                    "jaccard": round(sim, 3),
                    "shared_terms": sorted(inter)[:8],
                })
    pairs.sort(key=lambda x: (-x["jaccard"], x["tool_a"], x["tool_b"]))
    return pairs[:top_n]


def parse_tool_choice(raw_text: str, valid_names: set[str]) -> str:
    """Extract chosen tool name from model JSON response."""
    txt = (raw_text or "").strip()
    if not txt:
        return ""
    try:
        obj = json.loads(txt)
        if isinstance(obj, dict):
            val = str(obj.get("tool") or obj.get("name") or "").strip()
            return val
    except Exception:
        pass
    m = re.search(r'"tool"\s*:\s*"([^"]+)"', txt)
    if m:
        return m.group(1).strip()
    for name in sorted(valid_names, key=len, reverse=True):
        if name in txt:
            return name
    return ""


def judge_trial(chosen: str, expected: str, candidate_names: list[str], is_deferred: bool) -> dict:
    """Classify outcome into mutually exclusive categories:
    correct | wrong_tool | missed_by_search | none_or_invalid.
    """
    in_candidates = expected in candidate_names
    chosen_clean = chosen.strip()
    if is_deferred and not in_candidates:
        silent_wrong = bool(chosen_clean and chosen_clean.lower() != "none" and chosen_clean in candidate_names)
        return {
            "outcome": "missed_by_search",
            "in_candidates": False,
            "silent_wrong_on_miss": silent_wrong,
        }
    if chosen_clean == expected:
        return {"outcome": "correct", "in_candidates": True, "silent_wrong_on_miss": False}
    if chosen_clean in candidate_names:
        return {"outcome": "wrong_tool", "in_candidates": True, "silent_wrong_on_miss": False}
    return {"outcome": "none_or_invalid", "in_candidates": in_candidates, "silent_wrong_on_miss": False}


def call_ollama_pick(model: str, task_prompt: str, candidate_tools: list[dict], base_url: str = OLLAMA_URL) -> dict:
    cards = "\n".join(compact_tool_card(t) for t in candidate_tools)
    system_msg = (
        "You are an MCP tool router. Given a user request and a list of available MCP tools, "
        "select the SINGLE most appropriate tool name from the list. "
        "If none of the provided tools can fulfill the request accurately, set tool to \"none\". "
        "Reply ONLY with valid JSON: {\"tool\": \"<exact_tool_name_or_none>\"}."
    )
    user_msg = f"User request:\n{task_prompt}\n\nAvailable tools ({len(candidate_tools)}):\n{cards}\n\nReply ONLY JSON."
    # Ensure context window fits large tool lists without truncation
    est_tok = (len(system_msg) + len(user_msg)) // 3 + 512
    num_ctx = 4096 if est_tok < 3500 else (8192 if est_tok < 7500 else 16384)
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": system_msg},
            {"role": "user", "content": user_msg},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 60, "num_ctx": num_ctx},
    }
    if "gemma4" in model or "qwen3" in model:
        body["think"] = False
    t0 = time.time()
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=180) as r:
        d = json.loads(r.read().decode("utf-8"))
    elapsed_ms = int((time.time() - t0) * 1000)
    raw = (d.get("message") or {}).get("content") or ""
    return {
        "raw_response": raw.strip(),
        "prompt_tokens": int(d.get("prompt_eval_count") or 0),
        "eval_tokens": int(d.get("eval_count") or 0),
        "latency_ms": elapsed_ms,
        "num_ctx": num_ctx,
        "prompt_chars": len(system_msg) + len(user_msg),
    }


def build_pool(all_tools: list[dict], expected_name: str, distractors: list[str], size: int) -> list[dict]:
    """Deterministically construct a pool of `size` tools containing expected + hard distractors + other tools."""
    by_name = {t["name"]: t for t in all_tools}
    selected = []
    seen = set()
    for n in [expected_name] + list(distractors):
        if n in by_name and n not in seen and len(selected) < size:
            selected.append(by_name[n])
            seen.add(n)
    for t in all_tools:
        if len(selected) >= size:
            break
        if t["name"] not in seen:
            selected.append(t)
            seen.add(t["name"])
    # Sort alphabetically by tool name so position never leaks the answer
    selected.sort(key=lambda t: t["name"])
    return selected


def apply_rewrites(tools: list[dict], rewrites: dict[str, str]) -> list[dict]:
    out = []
    for t in tools:
        nt = dict(t)
        if t["name"] in rewrites:
            nt["description"] = rewrites[t["name"]]
        out.append(nt)
    return out


def cmd_inspect(args):
    meta, tools = load_tools(Path(args.tools))
    in_chars = sum(t.get("input_schema_chars") or len(json.dumps(t, ensure_ascii=False)) for t in tools)
    full_chars = sum(t.get("full_snap_chars") or len(json.dumps(t, ensure_ascii=False)) for t in tools)
    print(f"Tools: {len(tools)}")
    print(f"Input-schema chars: {in_chars:,} (~{in_chars // 4:,} est tokens at 4 chars/tok)")
    print(f"Full snapshot chars: {full_chars:,} (~{full_chars // 4:,} est tokens at 4 chars/tok)")
    print("\nTop 8 largest tools:")
    ranked = sorted(tools, key=lambda t: -(t.get("input_schema_chars") or len(json.dumps(t))))
    for t in ranked[:8]:
        sz = t.get("input_schema_chars") or len(json.dumps(t))
        print(f"  {t['name']:38s} {sz:6,d} chars")
    cols = find_collisions(tools, top_n=10)
    print(f"\nTop {len(cols)} description/name overlap pairs (Jaccard >= 0.35):")
    for c in cols:
        print(f"  {c['jaccard']:.3f}  {c['tool_a']} <-> {c['tool_b']}  shared={','.join(c['shared_terms'][:5])}")


def cmd_search_audit(args):
    _, tools = load_tools(Path(args.tools))
    tasks = load_tasks(Path(args.tasks))
    check_expected(tasks, tools, args.tools)
    if args.rewrites and Path(args.rewrites).exists():
        rw = json.loads(Path(args.rewrites).read_text(encoding="utf-8")).get("rewrites", {})
        tools = apply_rewrites(tools, rw)
    retriever = BM25Index(tools) if args.mode == "bm25" else EmbedIndex(tools, model=args.embed_model)
    hits = {"all": 0, "en": 0, "ja": 0}
    totals = {"all": 0, "en": 0, "ja": 0}
    misses = []
    for task in tasks:
        res = retriever.search(task["prompt"], top_k=args.top_k)
        names = [t["name"] for t, _ in res]
        ok = task["expected_tool"] in names
        lang = task.get("lang", "en")
        totals["all"] += 1
        totals[lang] = totals.get(lang, 0) + 1
        if ok:
            hits["all"] += 1
            hits[lang] = hits.get(lang, 0) + 1
        else:
            misses.append((task["id"], task["expected_tool"], names[:3]))
    rec_all = hits["all"] / totals["all"] if totals["all"] else 0.0
    print(f"Mode={args.mode} top_k={args.top_k} Recall@{args.top_k}: {hits['all']}/{totals['all']} ({rec_all*100:.1f}%)")
    for lg in ("en", "ja"):
        if totals.get(lg):
            print(f"  {lg}: {hits[lg]}/{totals[lg]} ({hits[lg]/totals[lg]*100:.1f}%)")
    if misses:
        print("Missed tasks:")
        for tid, exp, top3 in misses:
            print(f"  {tid}: expected={exp} | top3={top3}")
    if rec_all < args.fail_under:
        sys.exit(2)


def rank_of(results: list[tuple[dict, float]], name: str) -> int:
    """1-based rank, or 0 when the search did not return the tool at all."""
    for i, (t, _) in enumerate(results, 1):
        if t["name"] == name:
            return i
    return 0


def copied_terms(before: list[dict], after: list[dict], tasks: list[dict]) -> list[dict]:
    """Terms a rewrite added that also occur in the request it is scored on.

    A high share means the description was written from the test requests, so the
    improvement says nothing about requests nobody has seen yet.
    """
    old = {t["name"]: set(tokenize(tool_index_text(t))) for t in before}
    new = {t["name"]: set(tokenize(tool_index_text(t))) for t in after}
    out = []
    for task in tasks:
        n = task["expected_tool"]
        added = new.get(n, set()) - old.get(n, set())
        q = set(tokenize(task["prompt"]))
        if added and q:
            shared = added & q
            out.append({"id": task["id"], "tool": n, "shared": sorted(shared), "share_of_request": len(shared) / len(q)})
    return out


def compare_search(before: list[dict], after: list[dict], tasks: list[dict], make_index, top_k: int) -> list[dict]:
    """Rank of the expected tool before and after a change, for every request."""
    a, b = make_index(before), make_index(after)
    rows = []
    for task in tasks:
        n = task["expected_tool"]
        ra = rank_of(a.search(task["prompt"], top_k=len(before)), n)
        rb = rank_of(b.search(task["prompt"], top_k=len(after)), n)
        ina, inb = 0 < ra <= top_k, 0 < rb <= top_k
        state = "kept" if ina and inb else "lost" if ina else "gained" if inb else "missing"
        rows.append({"id": task["id"], "lang": task["lang"], "tool": n, "prompt": task["prompt"],
                     "before": ra, "after": rb, "state": state})
    return rows


def heldout_report(tools: list[dict], top_k: int = 5) -> dict:
    """BM25 before/after on requests whose authors never saw the rewrites (no model needed)."""
    doc = json.loads(DEFAULT_HELDOUT.read_text(encoding="utf-8"))
    tasks = load_tasks(DEFAULT_HELDOUT)
    rewritten = set(doc["rewritten_tools"])
    variants = {name: apply_rewrites(tools, json.loads(p.read_text(encoding="utf-8"))["rewrites"])
                for name, p in (("en", DEFAULT_REWRITES_EN), ("en_ja", DEFAULT_REWRITES))}
    rows = {name: compare_search(tools, after, tasks, BM25Index, top_k) for name, after in variants.items()}
    groups = []
    for role in ("rewritten", "neighbour"):
        for lang in ("en", "ja"):
            pick = [i for i, t in enumerate(tasks) if t["lang"] == lang and (t["expected_tool"] in rewritten) == (role == "rewritten")]
            g = {"role": role, "lang": lang, "n": len(pick),
                 "official": sum(rows["en"][i]["state"] in ("kept", "lost") for i in pick)}
            for name, rs in rows.items():
                g[name] = sum(rs[i]["state"] in ("kept", "gained") for i in pick)
                g[name + "_lost"] = sum(rs[i]["state"] == "lost" for i in pick)
            groups.append(g)
    return {"groups": groups, "dropped": len(doc["dropped"]), "top_k": top_k,
            "lost": [r for r in rows["en_ja"] if r["state"] == "lost"]}


def cmd_compare(args):
    _, before = load_tools(Path(args.before))
    if args.rewrites:
        doc = json.loads(Path(args.rewrites).read_text(encoding="utf-8"))
        after = apply_rewrites(before, doc.get("rewrites", doc))
    elif args.after:
        _, after = load_tools(Path(args.after))
    else:
        raise SystemExit("Give the changed definitions with --after tools.json or --rewrites rewrites.json")
    tasks = load_tasks(Path(args.tasks))
    check_expected(tasks, before, "--before")
    check_expected(tasks, after, "--after")
    make = BM25Index if args.mode == "bm25" else (lambda ts: EmbedIndex(ts, model=args.embed_model))
    rows = compare_search(before, after, tasks, make, args.top_k)
    n = len(rows)
    count = Counter(r["state"] for r in rows)
    ok_a, ok_b = count["kept"] + count["lost"], count["kept"] + count["gained"]
    print(f"Found in top {args.top_k} ({args.mode}): {ok_a}/{n} -> {ok_b}/{n}")
    show = lambda r: str(r) if r else "none"
    for state, title in (("lost", "LOST (found before, not after)"), ("gained", "Gained"), ("missing", "Still not found")):
        part = [r for r in rows if r["state"] == state]
        if part:
            print(f"\n{title}: {len(part)}")
            limit = 15 if state == "missing" else len(part)
            for r in part[:limit]:
                print(f"  {r['id']}  {r['tool']}  rank {show(r['before'])} -> {show(r['after'])}  {r['prompt'][:70]}")
            if len(part) > limit:
                print(f"  ... and {len(part) - limit} more")
    copied = [c for c in copied_terms(before, after, tasks) if c["share_of_request"] >= 0.3]
    if copied:
        print(f"\nWARNING: in {len(copied)} request(s), 30% or more of the terms were added to the description by this change.")
        print("The description may have been written from these requests. Score it on requests written without seeing it.")
        for c in copied[:8]:
            print(f"  {c['id']}  {c['tool']}  {c['share_of_request']*100:.0f}%  {', '.join(c['shared'][:8])}")
    if count["lost"] > args.max_lost:
        sys.exit(2)


def summarize_trials(trials: list[dict]) -> dict:
    groups = defaultdict(list)
    for tr in trials:
        key = (tr["variant"], tr["model"], tr["mode"], tr["lang"])
        groups[key].append(tr)
        groups[(tr["variant"], tr["model"], tr["mode"], "all")].append(tr)

    summary = []
    for (variant, model, mode, lang), rows in sorted(groups.items()):
        n = len(rows)
        c_ok = sum(1 for r in rows if r["outcome"] == "correct")
        c_wrong = sum(1 for r in rows if r["outcome"] == "wrong_tool")
        c_miss = sum(1 for r in rows if r["outcome"] == "missed_by_search")
        c_none = sum(1 for r in rows if r["outcome"] == "none_or_invalid")
        c_swm = sum(1 for r in rows if r.get("silent_wrong_on_miss"))
        avg_tok = round(sum(r["prompt_tokens"] for r in rows) / n, 1) if n else 0.0
        avg_ms = round(sum(r["latency_ms"] for r in rows) / n, 1) if n else 0.0
        summary.append({
            "variant": variant,
            "model": model,
            "mode": mode,
            "lang": lang,
            "n": n,
            "correct": c_ok,
            "wrong_tool": c_wrong,
            "missed_by_search": c_miss,
            "none_or_invalid": c_none,
            "silent_wrong_on_miss": c_swm,
            "accuracy_pct": round(100.0 * c_ok / n, 1) if n else 0.0,
            "miss_pct": round(100.0 * c_miss / n, 1) if n else 0.0,
            "wrong_pct": round(100.0 * c_wrong / n, 1) if n else 0.0,
            "avg_prompt_tokens": avg_tok,
            "avg_latency_ms": avg_ms,
        })
    return summary


def cmd_bench(args):
    meta, base_tools = load_tools(Path(args.tools))
    tasks = load_tasks(Path(args.tasks))
    models = [m.strip() for m in args.models.split(",") if m.strip()]
    modes = [m.strip() for m in args.modes.split(",") if m.strip()]

    variants = [("baseline", base_tools)]
    rewrites_meta = {}
    if args.rewrites and Path(args.rewrites).exists():
        rw_doc = json.loads(Path(args.rewrites).read_text(encoding="utf-8"))
        rewrites_meta = rw_doc
        rw_map = rw_doc.get("rewrites", {})
        if rw_map:
            variants.append(("rewritten", apply_rewrites(base_tools, rw_map)))

    trials = []
    for variant_name, tools in variants:
        active_modes = modes if variant_name == "baseline" else [m for m in modes if m in ("bm25_top5_158", "embed_top5_158", "full_15")]
        bm25 = BM25Index(tools) if any(m.startswith("bm25") for m in active_modes) else None
        embed = EmbedIndex(tools, model=args.embed_model) if any(m.startswith("embed") for m in active_modes) else None

        # Precompute search results per task so models see identical retrieved sets
        retrieved_cache = {}
        for mode in active_modes:
            for task in tasks:
                if mode == "bm25_top5_158":
                    retrieved_cache[(mode, task["id"])] = bm25.search(task["prompt"], top_k=5)
                elif mode == "embed_top5_158":
                    retrieved_cache[(mode, task["id"])] = embed.search(task["prompt"], top_k=5)

        for model in models:
            print(f"\n=== Variant={variant_name} Model={model} ===", flush=True)
            for mode in active_modes:
                t_mode = time.time()
                ok_cnt = 0
                for task in tasks:
                    is_deferred = mode in ("bm25_top5_158", "embed_top5_158")
                    if mode == "full_15":
                        cands = build_pool(tools, task["expected_tool"], task.get("hard_distractors", []), 15)
                        top_scores = []
                    elif mode == "full_60":
                        cands = build_pool(tools, task["expected_tool"], task.get("hard_distractors", []), 60)
                        top_scores = []
                    else:
                        pairs = retrieved_cache[(mode, task["id"])]
                        cands = [t for t, _ in pairs]
                        top_scores = [{"name": t["name"], "score": sc} for t, sc in pairs]

                    cand_names = [t["name"] for t in cands]
                    resp = call_ollama_pick(model, task["prompt"], cands)
                    chosen = parse_tool_choice(resp["raw_response"], set(cand_names))
                    verdict = judge_trial(chosen, task["expected_tool"], cand_names, is_deferred)
                    if verdict["outcome"] == "correct":
                        ok_cnt += 1
                    trials.append({
                        "variant": variant_name,
                        "model": model,
                        "mode": mode,
                        "task_id": task["id"],
                        "pair_id": task.get("pair_id", task["id"]),
                        "lang": task["lang"],
                        "category": task.get("category", ""),
                        "prompt": task["prompt"],
                        "expected_tool": task["expected_tool"],
                        "candidate_count": len(cands),
                        "candidates": cand_names,
                        "retrieved_scores": top_scores,
                        "chosen_tool": chosen,
                        "raw_response": resp["raw_response"],
                        "prompt_tokens": resp["prompt_tokens"],
                        "eval_tokens": resp["eval_tokens"],
                        "latency_ms": resp["latency_ms"],
                        "num_ctx": resp["num_ctx"],
                        **verdict,
                    })
                print(f"  {mode:16s}: {ok_cnt}/{len(tasks)} correct ({round(time.time()-t_mode,1)}s)", flush=True)

    out_trials = Path(args.out_trials)
    out_trials.parent.mkdir(parents=True, exist_ok=True)
    with out_trials.open("w", encoding="utf-8", newline="\n") as f:
        for tr in trials:
            f.write(json.dumps(tr, ensure_ascii=False) + "\n")

    summary = summarize_trials(trials)
    results = {
        "generated_at_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "source": meta.get("source", {}),
        "tool_count": len(base_tools),
        "task_count": len(tasks),
        "models": models,
        "modes": modes,
        "embed_model": args.embed_model,
        "rewrites_applied": list((rewrites_meta.get("rewrites") or {}).keys()),
        "rewrites_notes": rewrites_meta.get("notes", {}),
        "collisions_top10": find_collisions(base_tools, top_n=10),
        "summary": summary,
        "total_trials": len(trials),
    }
    out_results = Path(args.out_results)
    out_results.write_text(json.dumps(results, ensure_ascii=False, indent=2) + "\n", encoding="utf-8", newline="\n")
    print(f"\nSaved {len(trials)} trials to {out_trials} and summary to {out_results}")


def render_html(tools_doc: dict, tasks_doc: dict, results_doc: dict, trials: list[dict]) -> str:
    # Compact tool catalog embedded for client-side live BM25 sandbox & collision check
    compact_catalog = [
        {
            "name": t["name"],
            "title": t.get("title", ""),
            "description": t.get("description", ""),
            "input_schema_chars": t.get("input_schema_chars", 0),
            "full_snap_chars": t.get("full_snap_chars", 0),
            "params": list((t.get("parameters") or {}).keys()),
            "enums": [str(x) for v in (t.get("parameters") or {}).values()
                      if isinstance(v, dict) for x in v.get("enum") or []],
        }
        for t in tools_doc["tools"]
    ]
    heldout = heldout_report(tools_doc["tools"])
    if DEFAULT_EMBED_HELDOUT.is_file() and tools_doc == json.loads(DEFAULT_TOOLS.read_text(encoding="utf-8")):
        heldout["embedding"] = json.loads(DEFAULT_EMBED_HELDOUT.read_text(encoding="utf-8"))["summary"]
    payload = {
        "source": tools_doc.get("source", {}),
        "total_input_schema_chars": tools_doc.get("total_input_schema_chars", 0),
        "total_full_snap_chars": tools_doc.get("total_full_snap_chars", 0),
        "results": results_doc,
        "tasks": tasks_doc["tasks"],
        "trials": trials,
        "catalog": compact_catalog,
        "heldout": heldout,
    }
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tool Pick Observatory — 遅延ロードとツール競合におけるAIツール選択の実測</title>
<style>
  :root {{
    --bg: #0b1020; --panel: #131a2e; --panel2: #1a2340; --border: #2a3760;
    --text: #e8eefc; --muted: #98a6cc; --accent: #60a5fa;
    --ok: #34d399; --warn: #fbbf24; --bad: #f87171; --miss: #c084fc;
  }}
  * {{ box-sizing: border-box; }}
  body {{ margin: 0; font-family: system-ui, -apple-system, "Segoe UI", sans-serif; background: var(--bg); color: var(--text); line-height: 1.6; }}
  header {{ padding: 28px 20px 20px; border-bottom: 1px solid var(--border); background: linear-gradient(135deg, #0f172a, #172554); }}
  .wrap {{ max-width: 1120px; margin: 0 auto; padding: 0 16px; }}
  h1 {{ margin: 0 0 8px; font-size: clamp(1.35rem, 3vw, 2rem); }}
  .sub {{ color: var(--muted); font-size: 0.95rem; margin: 0; }}
  .badges {{ display: flex; flex-wrap: wrap; gap: 8px; margin-top: 12px; }}
  .badge {{ background: rgba(96,165,250,0.14); border: 1px solid rgba(96,165,250,0.35); color: #bfdbfe; padding: 3px 10px; border-radius: 999px; font-size: 0.8rem; }}
  section {{ margin: 24px 0; background: var(--panel); border: 1px solid var(--border); border-radius: 12px; padding: 18px; }}
  h2 {{ margin: 0 0 12px; font-size: 1.15rem; border-left: 4px solid var(--accent); padding-left: 10px; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }}
  select, input, textarea, button {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.9rem; font-family: inherit;
  }}
  button {{ cursor: pointer; background: #2563eb; border-color: #3b82f6; font-weight: 600; }}
  button.sec {{ background: var(--panel2); border-color: var(--border); font-weight: 500; }}
  button:hover {{ opacity: 0.92; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(220px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .card .k {{ color: var(--muted); font-size: 0.8rem; }}
  .card .v {{ font-size: 1.45rem; font-weight: 700; margin-top: 2px; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.86rem; overflow-x: auto; display: block; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .bar-wrap {{ display: flex; height: 14px; width: 170px; background: #0b1020; border-radius: 7px; overflow: hidden; border: 1px solid var(--border); }}
  .seg-ok {{ background: var(--ok); }}
  .seg-wrong {{ background: var(--bad); }}
  .seg-miss {{ background: var(--miss); }}
  .seg-none {{ background: var(--warn); }}
  .pill {{ display: inline-block; padding: 2px 8px; border-radius: 999px; font-size: 0.76rem; font-weight: 600; }}
  .p-correct {{ background: rgba(52,211,153,0.16); color: var(--ok); }}
  .p-wrong_tool {{ background: rgba(248,113,113,0.16); color: var(--bad); }}
  .p-missed_by_search {{ background: rgba(192,132,252,0.18); color: var(--miss); }}
  .p-none_or_invalid {{ background: rgba(251,191,36,0.16); color: var(--warn); }}
  .trial-box {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; margin-bottom: 10px; }}
  .mono {{ font-family: ui-monospace, SFMono-Regular, Consolas, monospace; font-size: 0.82rem; }}
  .split {{ display: grid; grid-template-columns: 1fr 1fr; gap: 14px; }}
  @media (max-width: 760px) {{ .split {{ grid-template-columns: 1fr; }} }}
  .note {{ color: var(--muted); font-size: 0.84rem; }}
  a {{ color: #93c5fd; }}
  .legend {{ display: flex; flex-wrap: wrap; gap: 12px; font-size: 0.82rem; color: var(--muted); margin-bottom: 8px; }}
  .dot {{ display: inline-block; width: 10px; height: 10px; border-radius: 50%; margin-right: 4px; vertical-align: middle; }}
</style>
</head>
<body>
<header>
  <div class="wrap">
    <h1>Tool Pick Observatory — そのツール、遅延ロードでAIに見つかるか？</h1>
    <p class="sub">公式 GitHub MCP Server（158ツール）実定義を使った、全載せ vs 遅延ロード（BM25 / 多言語埋め込み）× 日英タスクの公開実測＆説明文リライト実験台</p>
    <p style="margin:12px 0 0;"><a href="#own"><strong>自分のツールの説明文を、変える前と後で比べる</strong></a></p>
    <div class="badges" id="headerBadges"></div>
  </div>
</header>

<main class="wrap">
  <section>
    <h2>1. 要点（実測から見えた構造）</h2>
    <div class="grid" id="kpiGrid"></div>
    <p class="note">
      出典：<code>github/github-mcp-server</code> 公式 <code>__toolsnaps__</code>（commit <code id="srcCommit"></code>, MIT License）から重複バリアントを除いた 158 ユニークツール。
      すべての試行ログ（検索上位5件・実トークン数 <code>prompt_eval_count</code>・生JSON応答）はローカル実行の一次記録をそのまま埋め込んでいます。ブラウザ操作は完全ローカルで外部送信しません。
    </p>
  </section>

  <section>
    <h2>2. 条件別実測比較（正選択・誤選択・検索未発見・実トークン数）</h2>
    <div class="controls">
      <label>版：
        <select id="selVariant">
          <option value="baseline">ベースライン（公式原文のまま）</option>
          <option value="rewritten">説明文リライト後（介入版）</option>
        </select>
      </label>
      <label>言語：
        <select id="selLang">
          <option value="all">英語＋日本語（全24問）</option>
          <option value="en">英語プロンプト（12問）</option>
          <option value="ja">日本語プロンプト（12問）</option>
        </select>
      </label>
      <label>モデル：
        <select id="selModel"><option value="ALL">全モデル</option></select>
      </label>
    </div>
    <div class="legend">
      <span><span class="dot" style="background:var(--ok)"></span>正選択 (correct)</span>
      <span><span class="dot" style="background:var(--bad)"></span>候補内での誤選択 (wrong_tool)</span>
      <span><span class="dot" style="background:var(--miss)"></span>検索未発見 (missed_by_search)</span>
      <span><span class="dot" style="background:var(--warn)"></span>不使用/無効 (none_or_invalid)</span>
    </div>
    <table id="summaryTable">
      <thead>
        <tr>
          <th>モデル</th><th>条件</th><th>分布</th><th>正選択</th><th>誤選択</th><th>検索未発見</th><th>未発見時の黙誤選択</th><th>平均入力トークン</th><th>平均応答(ms)</th>
        </tr>
      </thead>
      <tbody></tbody>
    </table>
    <p class="note">「未発見時の黙誤選択」の読み方：この実測では、依頼文と共通する語が無い0点のツールも、BM25 の候補5件に詰めてモデルへ渡していました。qwen2.5 が公式の説明文・日本語で起こした6件のうち3件は、その0点のツールを選んだものです。0点を返さない検索なら起きない分が含まれます。いまの CLI とこのページの検索は、0点のツールを返しません。</p>
    <p class="note">追加測定（元の24問・公式説明文、qwen3.5:9b）：15ツール提示で22/24正解、bge-m3の上位5件を提示して23/24正解。<a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/trials_qwen35.jsonl">追加48試行のログ</a></p>
    <div id="rewriteDiffBox" style="margin-top:14px;"></div>
    <div id="heldoutBox" class="card" style="margin-top:14px;"></div>
  </section>

  <section>
    <h2>3. 全試行・失敗例リプレイ（ログそのまま検証）</h2>
    <div class="controls">
      <label>結果フィルタ：
        <select id="fltOutcome">
          <option value="FAIL">失敗のみ（誤選択・検索未発見・不使用）</option>
          <option value="missed_by_search">検索未発見のみ</option>
          <option value="wrong_tool">候補内での誤選択のみ</option>
          <option value="ALL">全件表示</option>
        </select>
      </label>
      <label>条件：
        <select id="fltMode">
          <option value="ALL">全条件</option>
          <option value="full_15">full_15</option>
          <option value="full_60">full_60</option>
          <option value="bm25_top5_158">bm25_top5_158</option>
          <option value="embed_top5_158">embed_top5_158</option>
        </select>
      </label>
      <label>言語：
        <select id="fltLang">
          <option value="ALL">日英すべて</option>
          <option value="en">英語のみ</option>
          <option value="ja">日本語のみ</option>
        </select>
      </label>
      <label>版：
        <select id="fltVariant">
          <option value="baseline">baseline</option>
          <option value="rewritten">rewritten</option>
        </select>
      </label>
    </div>
    <div id="trialList" tabindex="0" style="max-height:620px;overflow:auto;"></div>
    <p class="note"><a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/trials.jsonl">元の336試行の全ログ（JSONL）</a></p>
  </section>

  <section>
    <h2>4. ライブ実験台：自分のツール説明文・クエリが158ツール中でTop-5に入るか試す（完全ローカル）</h2>
    <p class="note">公式158ツールの中に、自作ツールや説明文リライト案を混ぜたときの BM25 Tool Search 順位（Top-5 に入るか落ちるか）と紛らわしい競合をその場で検証します。</p>
    <div class="split">
      <div>
        <label class="note">① 対象ツール（既存158ツールから選ぶか、新規名を入力）：</label><br>
        <select id="sbToolSelect" style="width:100%;margin:4px 0 8px;"></select>
        <label class="note">② ツール説明文（ここを書き換えて即再テスト）：</label><br>
        <textarea id="sbDesc" rows="5" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note">③ ユーザー依頼文（英語でも日本語でも可）：</label><br>
        <input id="sbQuery" type="text" style="width:100%;margin:4px 0 8px;" value="Post a general conversation comment saying LGTM on pull request #142">
        <div class="controls">
          <button id="sbRunBtn" type="button">BM25 Top-5 を試す</button>
          <button id="sbResetBtn" type="button" class="sec">公式原文に戻す</button>
        </div>
      </div>
      <div>
        <div id="sbResult" class="card" style="min-height:240px;"></div>
      </div>
    </div>
  </section>

  <section id="own">
    <h2>5. 自分のツールで試す：説明文を変える前と後（外部送信なし）</h2>
    <p class="note">MCP Inspector などで取った <code>tools/list</code> の JSON を貼り、依頼文と正解のツールを1行ずつ書くと、依頼ごとに BM25 検索の順位を出します。「変更後」も貼ると、見つからなくなった依頼を先頭に並べます。</p>
    <div class="split">
      <div>
        <label class="note" for="ownBefore">① 変更前の tools/list JSON</label>
        <textarea id="ownBefore" rows="7" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note" for="ownAfter">② 変更後の JSON（説明文を変えたツールだけでもよい。空なら変更前だけを調べる）</label>
        <textarea id="ownAfter" rows="4" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note" for="ownTasks">③ 1行に1つ：<code>ツール名: 依頼文</code></label>
        <textarea id="ownTasks" rows="5" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <div class="controls">
          <button id="ownRun" type="button">順位を比べる</button>
          <button id="ownSample" type="button" class="sec">例を入れる</button>
        </div>
      </div>
      <div id="ownOut" class="card" style="min-height:240px;"><span class="note">「例を入れる」を押すと、1つの説明文を良くしたつもりで隣のツールが見つからなくなる例が動きます。</span></div>
    </div>
  </section>

  <section>
    <h2>6. 再現コマンドと限界</h2>
    <pre class="mono" style="background:#080c18;padding:12px;border-radius:8px;overflow-x:auto;">git clone https://github.com/TroroOrosi/tool-pick-observatory.git
cd tool-pick-observatory
python -I toolpick.py inspect
python -I toolpick.py search-audit --mode bm25 --top-k 5
python -I toolpick.py compare --tasks data/tasks_heldout.json --rewrites data/rewrites.json
python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv
python -I toolpick.py bench --models gemma4:e4b-it-qat,qwen2.5:latest
python -I toolpick.py build</pre>
    <p class="note">
      <strong>限界の明記：</strong> 本ページの初期実測はローカル軽量モデル（2ファミリー）と決定論的 BM25 / bge-m3 検索器による 24 タスク（日英12対）の予備実測です。初見の依頼文192件は BM25 の順位だけを測っており、モデルの選択と埋め込み検索ではまだ測っていません。商用フロンティアモデル（Claude / GPT / Gemini の組み込み Tool Search）そのものではありません。次の拡張で商用モデル・他サーバー（Playwright / Notion / 自作MCP）を追加し、定点観測として蓄積します。
      <br>リポジトリ：<a href="https://github.com/TroroOrosi/tool-pick-observatory">TroroOrosi/tool-pick-observatory</a> ／ FORMEIA 事業トップ：<a href="https://troroorosi.github.io/">troroorosi.github.io</a>
    </p>
  </section>
</main>

<script>
const DATA = {blob};

const STOP = new Set(["a","an","the","of","to","in","on","for","with","by","or","and","is","are","be","this","that","from","at","as","it","if","not","can","will","use","only","when","all","any","into","about","specific"]);
function tokenize(text) {{
  if (!text) return [];
  const sc = text.replace(/([a-z])([A-Z])/g, "$1 $2").toLowerCase();
  const words = (sc.match(/[a-z0-9]+/g) || []).filter(w => w.length > 1 && !STOP.has(w));
  const cjk = text.match(/[\u3040-\u30ff\u4e00-\u9fff]+/g) || [];
  for (const run of cjk) {{
    if (run.length === 1) words.push(run);
    else for (let i = 0; i < run.length - 1; i++) words.push(run.slice(i, i + 2));
  }}
  return words;
}}

function indexText(t) {{
  const props = (t.inputSchema && t.inputSchema.properties) || {{}};
  const params = t.params || Object.keys(props);
  const enums = t.enums || Object.values(props).flatMap(p => (p && p.enum) || []);
  return [t.name, t.name.replace(/_/g, " "), t.title || "", t.description || "", ...params, ...enums].join(" ");
}}

function bm25Search(tools, query, topK = 5) {{
  const docs = tools.map(t => tokenize(indexText(t)));
  const avgdl = docs.reduce((a, d) => a + d.length, 0) / Math.max(docs.length, 1);
  const df = new Map();
  const tfs = docs.map(d => {{
    const m = new Map();
    for (const w of d) m.set(w, (m.get(w) || 0) + 1);
    for (const k of m.keys()) df.set(k, (df.get(k) || 0) + 1);
    return m;
  }});
  const N = tools.length;
  const qtoks = tokenize(query);
  const scored = tools.map((t, idx) => {{
    const tf = tfs[idx], dl = docs[idx].length || 1;
    let s = 0;
    for (const term of qtoks) {{
      const f = tf.get(term);
      if (!f) continue;
      const idf = Math.log(1 + (N - (df.get(term) || 0) + 0.5) / ((df.get(term) || 0) + 0.5));
      s += idf * (f * 2.5) / (f + 1.5 * (0.25 + 0.75 * dl / avgdl));
    }}
    return {{ tool: t, score: s }};
  }});
  const found = scored.filter(x => x.score > 0);
  found.sort((a, b) => (b.score - a.score) || (a.tool.name < b.tool.name ? -1 : 1));
  return found.slice(0, topK);
}}

function esc(s) {{
  return String(s ?? "").replace(/[&<>"]/g, c => ({{"&":"&amp;","<":"&lt;",">":"&gt;",'"':"&quot;"}}[c]));
}}

function initHeader() {{
  document.getElementById("srcCommit").textContent = (DATA.source.commit || "").slice(0, 10);
  const badges = [
    `公式実在ツール: ${{DATA.catalog.length}} 件`,
    `入力スキーマ総量: ${{Math.round(DATA.total_input_schema_chars / 1000)}}K文字`,
    `総実測試行数: ${{DATA.trials.length}} 回`,
    `モデル: ${{DATA.results.models.join(" / ")}}`,
    `更新: ${{DATA.results.generated_at_utc}}`
  ];
  document.getElementById("headerBadges").innerHTML = badges.map(b => `<span class="badge">${{esc(b)}}</span>`).join("");

  const s = DATA.results.summary.filter(r => r.variant === "baseline" && r.lang === "all");
  const full60 = s.filter(r => r.mode === "full_60");
  const bm25All = s.filter(r => r.mode === "bm25_top5_158");
  const bm25Ja = DATA.results.summary.filter(r => r.variant === "baseline" && r.mode === "bm25_top5_158" && r.lang === "ja");
  const embJa = DATA.results.summary.filter(r => r.variant === "baseline" && r.mode === "embed_top5_158" && r.lang === "ja");
  const avg = (arr, k) => arr.length ? (arr.reduce((a, x) => a + x[k], 0) / arr.length).toFixed(1) : "-";
  const tokSave = (full60.length && bm25All.length)
    ? (100 * (1 - (bm25All.reduce((a,x)=>a+x.avg_prompt_tokens,0)/bm25All.length) / (full60.reduce((a,x)=>a+x.avg_prompt_tokens,0)/full60.length))).toFixed(1) + "%"
    : "-";

  const kpis = [
    ["遅延ロードの入力トークン削減 (vs 60ツール全載せ)", tokSave, "bm25_top5_158 vs full_60 平均実トークン"],
    ["60ツール全載せ 正選択率 (日英平均)", avg(full60, "accuracy_pct") + "%", "2モデル平均"],
    ["BM25遅延ロード 日本語タスク検索未発見率", avg(bm25Ja, "miss_pct") + "%", "英語定義に対し日本語依頼がTop-5から脱落"],
    ["多言語埋め込み(bge-m3) 日本語タスク正選択率", avg(embJa, "accuracy_pct") + "%", "検索器の差だけで正選択がどれだけ戻るか"],
    ...["ja", "en"].map(lang => {{
      const g = DATA.heldout.groups.find(x => x.role === "rewritten" && x.lang === lang);
      return lang === "ja"
        ? ["説明文に日本語を1文足した4ツール：初見の日本語依頼が5位以内", `${{g.official}}/${{g.n}} → ${{g.en_ja}}/${{g.n}}`, "BM25。依頼文はリライト文を知らない書き手のもの"]
        : ["同じ4ツールの英語だけを書き直した場合：初見の英語依頼が5位以内", `${{g.official}}/${{g.n}} → ${{g.en}}/${{g.n}}`, "BM25。書き直してもほとんど変わらない"];
    }})
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([k,v,d]) =>
    `<div class="card"><div class="k">${{esc(k)}}</div><div class="v">${{esc(v)}}</div><div class="note">${{esc(d)}}</div></div>`
  ).join("");

  const selM = document.getElementById("selModel");
  for (const m of DATA.results.models) {{
    const o = document.createElement("option"); o.value = m; o.textContent = m; selM.appendChild(o);
  }}
}}

function renderSummary() {{
  const variant = document.getElementById("selVariant").value;
  const lang = document.getElementById("selLang").value;
  const model = document.getElementById("selModel").value;
  const rows = DATA.results.summary.filter(r => r.variant === variant && r.lang === lang && (model === "ALL" || r.model === model));
  const tb = document.querySelector("#summaryTable tbody");
  tb.innerHTML = rows.map(r => {{
    const pOk = (100 * r.correct / r.n).toFixed(1);
    const pW = (100 * r.wrong_tool / r.n).toFixed(1);
    const pM = (100 * r.missed_by_search / r.n).toFixed(1);
    const pN = (100 * r.none_or_invalid / r.n).toFixed(1);
    return `<tr>
      <td class="mono">${{esc(r.model)}}</td>
      <td class="mono">${{esc(r.mode)}}</td>
      <td><div class="bar-wrap" title="正:${{r.correct}} 誤:${{r.wrong_tool}} 未発見:${{r.missed_by_search}} 不使用:${{r.none_or_invalid}}">
        <div class="seg-ok" style="width:${{pOk}}%"></div>
        <div class="seg-wrong" style="width:${{pW}}%"></div>
        <div class="seg-miss" style="width:${{pM}}%"></div>
        <div class="seg-none" style="width:${{pN}}%"></div>
      </div></td>
      <td><strong>${{r.correct}}/${{r.n}}</strong> (${{r.accuracy_pct}}%)</td>
      <td>${{r.wrong_tool}}/${{r.n}}</td>
      <td>${{r.missed_by_search}}/${{r.n}} (${{r.miss_pct}}%)</td>
      <td>${{r.silent_wrong_on_miss}}/${{r.missed_by_search}}</td>
      <td class="mono">${{Math.round(r.avg_prompt_tokens)}}</td>
      <td class="mono">${{Math.round(r.avg_latency_ms)}}</td>
    </tr>`;
  }}).join("") || `<tr><td colspan="9" class="note">該当データなし</td></tr>`;

  const rwBox = document.getElementById("rewriteDiffBox");
  const rwApplied = DATA.results.rewrites_applied || [];
  if (rwApplied.length) {{
    const baseBm25 = DATA.results.summary.filter(r => r.variant === "baseline" && r.mode === "bm25_top5_158" && r.lang === "all");
    const rwBm25 = DATA.results.summary.filter(r => r.variant === "rewritten" && r.mode === "bm25_top5_158" && r.lang === "all");
    const lines = baseBm25.map(b => {{
      const a = rwBm25.find(x => x.model === b.model);
      if (!a) return "";
      return `<li><code>${{esc(b.model)}}</code> (BM25 top-5 全24問): 正選択 <strong>${{b.correct}}/${{b.n}} (${{b.accuracy_pct}}%) → ${{a.correct}}/${{a.n}} (${{a.accuracy_pct}}%)</strong> / 検索未発見 ${{b.missed_by_search}} → ${{a.missed_by_search}}</li>`;
    }}).join("");
    rwBox.innerHTML = `<div class="card"><div class="k">説明文リライト介入の前後比較（対象 ${{rwApplied.length}} ツール：<code>${{esc(rwApplied.join(", "))}}</code>）</div><ul style="margin:6px 0 0 18px;padding:0;">${{lines}}</ul><p class="note" style="margin:8px 0 0;">この改善は割り引いて読んでください。リライト文は、採点に使ったこの24問を見て書かれ、同じ言い回しを含みます。リライト文を知らない書き手の依頼文で測り直した結果が、次の表です。</p></div>`;
  }}
}}

function renderHeldout() {{
  const h = DATA.heldout;
  const role = {{ rewritten: "説明文を変えた4ツールへの依頼", neighbour: "変えていない近くの12ツールへの依頼" }};
  const lang = {{ en: "英語", ja: "日本語" }};
  const cell = (g, k) => `<td>${{g[k]}}/${{g.n}}${{g[k + "_lost"] ? ` <span class="pill p-wrong_tool">新たに未発見 ${{g[k + "_lost"]}}</span>` : ""}}</td>`;
  document.getElementById("heldoutBox").innerHTML = `
    <div><strong>初めて見る依頼文での結果（BM25 検索で5位以内に入った件数）</strong></div>
    <table style="margin-top:8px;"><thead><tr><th>依頼</th><th>言語</th><th>公式の説明文</th><th>英語だけ書き直し</th><th>英語＋日本語1文</th></tr></thead>
    <tbody>${{h.groups.map(g => `<tr><td>${{role[g.role]}}</td><td>${{lang[g.lang]}}</td><td>${{g.official}}/${{g.n}}</td>${{cell(g, "en")}}${{cell(g, "en_ja")}}</tr>`).join("")}}</tbody></table>
    ${{h.lost.length ? `<div class="note" style="margin-top:8px;">説明文を直した結果、見つからなくなった依頼：</div><ul style="margin:4px 0 0 18px;padding:0;">${{h.lost.map(r => `<li>${{esc(r.prompt)}} <span class="mono">${{esc(r.tool)}} ${{r.before}}位 → ${{r.after ? r.after + "位" : "一致なし"}}</span></li>`).join("")}}</ul>` : ""}}
    ${{h.embedding ? `<p><strong>多言語埋め込み検索（bge-m3、同じ192件）</strong>：公式 ${{h.embedding.all.official}} → リライト後 ${{h.embedding.all.rewritten}} 件が5位以内。新たに圏内 ${{h.embedding.all.gained}} 件、圏外 ${{h.embedding.all.lost}} 件。<a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/embed_heldout.json">全192件の順位と候補</a></p>` : ""}}
    <p class="note" style="margin:8px 0 0;">指定した基準ツール名で採点しています。たとえば H020 のリアクションには、基準に含めた add_issue_comment のほかに add_issue_comment_reaction も使えます。</p>
    <p class="note" style="margin:8px 0 0;">依頼文は Gemini と Grok が、公式の説明文だけを読んで書きました。正解は別のAIにも付けさせ、${{h.dropped ? `食い違った ${{h.dropped}} 件は外しました` : "食い違いは0件でした"}}。測ったのは検索の順位だけで、モデルの選択はまだです。</p>`;
}}

function renderTrials() {{
  const fo = document.getElementById("fltOutcome").value;
  const fm = document.getElementById("fltMode").value;
  const fl = document.getElementById("fltLang").value;
  const fv = document.getElementById("fltVariant").value;
  const rows = DATA.trials.filter(t => {{
    if (t.variant !== fv) return false;
    if (fm !== "ALL" && t.mode !== fm) return false;
    if (fl !== "ALL" && t.lang !== fl) return false;
    if (fo === "FAIL") return t.outcome !== "correct";
    if (fo !== "ALL" && t.outcome !== fo) return false;
    return true;
  }});
  const box = document.getElementById("trialList");
  box.innerHTML = `<p class="note">表示件数：${{rows.length}} 件（最大40件まで表示）</p>` + rows.slice(0, 40).map(t => {{
    const topStr = (t.retrieved_scores && t.retrieved_scores.length)
      ? t.retrieved_scores.map((x,i) => `${{i+1}}. ${{x.name}} (${{x.score}})`).join(" / ")
      : `全${{t.candidate_count}}ツール展開`;
    const swm = t.silent_wrong_on_miss ? ' <span class="pill p-wrong_tool">未発見なのに別ツールを誤選択</span>' : '';
    return `<div class="trial-box">
      <div style="display:flex;flex-wrap:wrap;gap:8px;align-items:center;margin-bottom:6px;">
        <span class="pill p-${{esc(t.outcome)}}">${{esc(t.outcome)}}</span>${{swm}}
        <span class="mono">${{esc(t.task_id)}}</span>
        <span class="mono" style="color:var(--muted)">${{esc(t.model)}} · ${{esc(t.mode)}} · ${{t.prompt_tokens}} tok · ${{t.latency_ms}}ms</span>
      </div>
      <div style="margin-bottom:4px;"><strong>依頼：</strong>${{esc(t.prompt)}}</div>
      <div class="mono"><strong>正解：</strong>${{esc(t.expected_tool)}} ／ <strong>モデル選択：</strong>${{esc(t.chosen_tool || "(空)")}}</div>
      <div class="note mono" style="margin-top:4px;">候補/検索結果：${{esc(topStr)}}</div>
    </div>`;
  }}).join("");
}}

function initSandbox() {{
  const sel = document.getElementById("sbToolSelect");
  for (const t of DATA.catalog) {{
    const o = document.createElement("option");
    o.value = t.name; o.textContent = `${{t.name}} — ${{(t.title || t.description).slice(0, 50)}}`;
    sel.appendChild(o);
  }}
  sel.value = "add_issue_comment";
  const loadTool = () => {{
    const t = DATA.catalog.find(x => x.name === sel.value);
    if (t) document.getElementById("sbDesc").value = t.description || "";
  }};
  sel.addEventListener("change", () => {{ loadTool(); runSandbox(); }});
  document.getElementById("sbResetBtn").addEventListener("click", () => {{ loadTool(); runSandbox(); }});
  document.getElementById("sbRunBtn").addEventListener("click", runSandbox);
  loadTool();
  runSandbox();
}}

function runSandbox() {{
  const targetName = document.getElementById("sbToolSelect").value;
  const customDesc = document.getElementById("sbDesc").value;
  const query = document.getElementById("sbQuery").value;
  const patched = DATA.catalog.map(t => t.name === targetName ? {{ ...t, description: customDesc }} : t);
  const fullRank = bm25Search(patched, query, patched.length);
  const pos = fullRank.findIndex(x => x.tool.name === targetName) + 1;
  const top5 = fullRank.slice(0, 5);
  const status = pos > 0 && pos <= 5
    ? `<span class="pill p-correct">Top-5 発見 (現在 ${{pos}}位 / 158)</span>`
    : `<span class="pill p-missed_by_search">Top-5 圏外＝未発見（${{pos ? `現在 ${{pos}}位 / 158` : "依頼文と共通する語が1つも無い"}}）</span>`;
  document.getElementById("sbResult").innerHTML = `
    <div style="margin-bottom:8px;">対象ツール <code>${{esc(targetName)}}</code>：${{status}}</div>
    <div class="k">BM25 検索 Top-5 候補：</div>
    <ol class="mono" style="margin:6px 0 0 18px;padding:0;">
      ${{top5.map(x => `<li style="${{x.tool.name===targetName ? 'color:var(--ok);font-weight:700;' : ''}}">${{esc(x.tool.name)}} (score=${{x.score.toFixed(3)}})</li>`).join("") || "<li>該当なし</li>"}}
    </ol>
  `;
}}

function parseTools(id, label) {{
  const text = document.getElementById(id).value.trim();
  if (!text) return null;
  let raw;
  try {{ raw = JSON.parse(text); }} catch (e) {{ throw new Error(`${{label}}が JSON として読めません（${{e.message}}）`); }}
  const arr = Array.isArray(raw) ? raw : (raw.tools || (raw.result && raw.result.tools));
  if (!Array.isArray(arr) || !arr.length || arr.some(t => !t || typeof t.name !== "string")) throw new Error(`${{label}}に tools の配列（name つき）がありません`);
  return arr;
}}

function overlaps(tools) {{
  const sets = tools.map(t => new Set(tokenize(`${{t.name}} ${{t.title||""}} ${{t.description||""}}`)));
  const out = [];
  for (let i = 0; i < tools.length; i++) for (let j = i + 1; j < tools.length; j++) {{
    const a = sets[i], b = sets[j];
    if (!a.size || !b.size) continue;
    let inter = 0;
    for (const x of a) if (b.has(x)) inter++;
    const sim = inter / (a.size + b.size - inter);
    if (sim >= 0.35) out.push({{ a: tools[i].name, b: tools[j].name, sim }});
  }}
  return out.sort((x, y) => y.sim - x.sim);
}}

function runOwn() {{
  const out = document.getElementById("ownOut");
  try {{
    const before = parseTools("ownBefore", "変更前");
    if (!before) throw new Error("変更前の JSON を貼ってください");
    const patch = parseTools("ownAfter", "変更後");
    const known = new Set(before.map(t => t.name));
    const after = patch && before.map(t => patch.find(p => p.name === t.name) || t).concat(patch.filter(p => !known.has(p.name)));
    const tasks = document.getElementById("ownTasks").value.split("\\n").map(l => l.trim()).filter(l => l && !l.startsWith("#")).map(l => {{
      const m = l.match(/^([^\\s:：]+)\\s*[:：\\t]\\s*(.+)$/);
      if (!m) throw new Error(`「ツール名: 依頼文」の形で読めない行：${{l}}`);
      if (!known.has(m[1])) throw new Error(`変更前の JSON に無いツール名：${{m[1]}}`);
      return {{ tool: m[1], prompt: m[2] }};
    }});
    const rank = (tools, t) => bm25Search(tools, t.prompt, tools.length).findIndex(x => x.tool.name === t.tool) + 1;
    const hit = r => r > 0 && r <= 5;
    const rows = tasks.map(t => {{
      const a = rank(before, t), b = after ? rank(after, t) : a;
      return {{ ...t, a, b, state: hit(a) && !hit(b) ? 0 : !hit(b) ? 1 : !hit(a) ? 2 : 3 }};
    }}).sort((x, y) => x.state - y.state);
    const names = [["p-wrong_tool", "見つからなくなった"], ["p-missed_by_search", "未発見"], ["p-correct", "見つかるようになった"], ["p-correct", "見つかる"]];
    const show = r => r ? `${{r}}位` : "一致なし";
    const lost = rows.filter(r => r.state === 0).length;
    const cols = overlaps(after || before);
    out.innerHTML = (rows.length ? `
      <div><strong>5位以内：${{rows.filter(r => hit(r.a)).length}}/${{rows.length}}${{after ? ` → ${{rows.filter(r => hit(r.b)).length}}/${{rows.length}}` : ""}}</strong>${{lost ? ` <span class="pill p-wrong_tool">この変更で ${{lost}} 件が見つからなくなった</span>` : ""}}</div>
      <ul style="list-style:none;margin:8px 0;padding:0;">${{rows.map(r => `<li style="padding:6px 0;border-bottom:1px solid var(--border);"><span class="pill ${{names[r.state][0]}}">${{names[r.state][1]}}</span> <span class="mono">${{esc(r.tool)}} ${{after ? `${{show(r.a)}} → ${{show(r.b)}}` : show(r.b)}}</span><br>${{esc(r.prompt)}}</li>`).join("")}}</ul>`
      : `<div class="note">③に依頼文を書くと順位が出ます。</div>`) + `
      <div class="note">ツール ${{(after || before).length}} 件、JSON 約 ${{JSON.stringify(after || before).length.toLocaleString()}} 文字。説明文が似た組（Jaccard 0.35 以上）：${{cols.length}} 組</div>
      <ul class="mono" style="margin:4px 0 0 18px;padding:0;">${{cols.slice(0, 8).map(c => `<li>${{c.sim.toFixed(2)}} ${{esc(c.a)}} ↔ ${{esc(c.b)}}</li>`).join("")}}</ul>`;
  }} catch (e) {{
    out.innerHTML = `<span style="color:var(--bad)">${{esc(e.message)}}</span>`;
  }}
}}

function fillOwnSample() {{
  const tool = ([name, description]) => ({{ name, description, inputSchema: {{ type: "object", properties: {{ id: {{ type: "string" }} }} }} }});
  const before = [["refund_payment", "Return money for a payment."], ["cancel_order", "Stop an order before it ships."], ["pause_order", "Hold an order until a date. The customer can cancel the hold."], ["return_order", "Start a return for a delivered order. You can cancel a return."], ["split_order", "Split an order into two shipments."], ["cancel_subscription", "Cancel a subscription."], ["update_subscription", "Change the plan of a subscription, or cancel a planned change."], ["cancel_shipment", "Cancel a courier pickup for a shipment."], ["cancel_quote", "Cancel a quote a customer asked for."]].map(tool);
  const after = [["refund_payment", "Return money to a customer. Use this to cancel, void or reverse a charge, to cancel a payment, or to refund a purchase the customer wants to cancel."]].map(tool);
  const tasks = [["refund_payment", "void the charge from yesterday"], ["cancel_order", "the customer wants to cancel a purchase, it has not shipped"], ["cancel_subscription", "cancel my subscription"], ["split_order", "send this order in two shipments"]];
  document.getElementById("ownBefore").value = JSON.stringify({{ tools: before }}, null, 1);
  document.getElementById("ownAfter").value = JSON.stringify({{ tools: after }}, null, 1);
  document.getElementById("ownTasks").value = tasks.map(t => t.join(": ")).join("\\n");
  runOwn();
}}
document.getElementById("ownRun").addEventListener("click", runOwn);
document.getElementById("ownSample").addEventListener("click", fillOwnSample);

["selVariant","selLang","selModel"].forEach(id => document.getElementById(id).addEventListener("change", renderSummary));
["fltOutcome","fltMode","fltLang","fltVariant"].forEach(id => document.getElementById(id).addEventListener("change", renderTrials));

initHeader();
renderSummary();
renderHeldout();
renderTrials();
initSandbox();
</script>
</body>
</html>
"""


def cmd_build(args):
    tools_doc, _ = load_tools(Path(args.tools))
    tasks_doc = json.loads(Path(args.tasks).read_text(encoding="utf-8"))
    results_doc = json.loads(Path(args.results).read_text(encoding="utf-8"))
    trials = [
        json.loads(line)
        for line in Path(args.trials).read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    html = render_html(tools_doc, tasks_doc, results_doc, trials)
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(html, encoding="utf-8", newline="\n")
    print(f"Built {out} ({len(html):,} chars, {len(trials)} trials embedded)")


def main():
    p = argparse.ArgumentParser(description="Tool Pick Observatory CLI")
    sub = p.add_subparsers(dest="cmd", required=True)

    p_ins = sub.add_parser("inspect", help="Inspect schema bloat and tool overlap pairs")
    p_ins.add_argument("tools", nargs="?", default=str(DEFAULT_TOOLS))
    p_ins.set_defaults(func=cmd_inspect)

    p_aud = sub.add_parser("search-audit", help="Audit Tool Search recall (missed rate) without LLM calls")
    p_aud.add_argument("--tools", default=str(DEFAULT_TOOLS))
    p_aud.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p_aud.add_argument("--mode", choices=["bm25", "embed"], default="bm25")
    p_aud.add_argument("--embed-model", default="bge-m3:latest")
    p_aud.add_argument("--top-k", type=int, default=5)
    p_aud.add_argument("--rewrites", default="")
    p_aud.add_argument("--fail-under", type=float, default=0.0)
    p_aud.set_defaults(func=cmd_search_audit)

    p_cmp = sub.add_parser("compare", help="Compare search ranks before and after a description change; exit 2 if a request is lost")
    p_cmp.add_argument("--before", default=str(DEFAULT_TOOLS), help="tools/list JSON before the change")
    p_cmp.add_argument("--after", default="", help="tools/list JSON after the change")
    p_cmp.add_argument("--rewrites", default="", help="JSON of {tool_name: new description}, instead of --after")
    p_cmp.add_argument("--tasks", default=str(DEFAULT_TASKS), help="JSON, or text lines of tool_name<TAB>request")
    p_cmp.add_argument("--mode", choices=["bm25", "embed"], default="bm25")
    p_cmp.add_argument("--embed-model", default="bge-m3:latest")
    p_cmp.add_argument("--top-k", type=int, default=5)
    p_cmp.add_argument("--max-lost", type=int, default=0, help="exit 2 when more requests than this are lost")
    p_cmp.set_defaults(func=cmd_compare)

    p_b = sub.add_parser("bench", help="Run live model selection benchmark across Full vs Deferred modes")
    p_b.add_argument("--tools", default=str(DEFAULT_TOOLS))
    p_b.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p_b.add_argument("--models", default="gemma4:e4b-it-qat,qwen2.5:latest")
    p_b.add_argument("--modes", default="full_15,full_60,bm25_top5_158,embed_top5_158")
    p_b.add_argument("--embed-model", default="bge-m3:latest")
    p_b.add_argument("--rewrites", default=str(DEFAULT_REWRITES))
    p_b.add_argument("--out-trials", default=str(DEFAULT_TRIALS))
    p_b.add_argument("--out-results", default=str(DEFAULT_RESULTS))
    p_b.set_defaults(func=cmd_bench)

    p_bld = sub.add_parser("build", help="Build standalone HTML observatory from measured results")
    p_bld.add_argument("--tools", default=str(DEFAULT_TOOLS))
    p_bld.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p_bld.add_argument("--results", default=str(DEFAULT_RESULTS))
    p_bld.add_argument("--trials", default=str(DEFAULT_TRIALS))
    p_bld.add_argument("--out", default=str(DEFAULT_HTML))
    p_bld.set_defaults(func=cmd_build)

    args = p.parse_args()
    sys.stdout.reconfigure(errors="replace")  # requests may hold characters a Windows console cannot print
    try:
        args.func(args)
    except urllib.error.HTTPError as e:
        raise SystemExit(f"Ollama answered {e.code}: {e.read().decode('utf-8', 'replace')[:300]}")
    except urllib.error.URLError as e:
        raise SystemExit(f"Cannot reach Ollama at {OLLAMA_URL} ({e.reason}). Start it, or use --mode bm25, which needs no model.")


if __name__ == "__main__":
    main()
