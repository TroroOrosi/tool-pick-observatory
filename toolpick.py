#!/usr/bin/env python3
"""Tool Pick Observatory CLI (standard-library only).

Measure and regression-test how AI models pick MCP tools under:
  - Real-product agent-written Tool Search queries (BM25 / multilingual embedding, 1-shot, retry, deferred name-list)
  - Passive raw-prompt baselines (Compact Full Schema 15/60 vs BM25 / bge-m3 top-5)
  - Description Rewrite Interventions (Before vs After, including BM25 length-penalty regressions)

Commands:
  python -I toolpick.py inspect [tools.json]
  python -I toolpick.py search-audit [--tools ...] [--tasks ...] [--queries ... --queries-model ...] [--mode bm25|embed] [--top-k 5] [--fail-under 0.0]
  python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv [--queries FILE | --query-model MODEL] [--mode bm25|embed]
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
DEFAULT_AGENT_24 = ROOT / "data" / "agent_queries_24.json"
DEFAULT_AGENT_192 = ROOT / "data" / "agent_heldout_192.json"
DEFAULT_HTML = ROOT / "docs" / "index.html"
OLLAMA_URL = "http://127.0.0.1:11434"

AGENT_QUERY_SYS = (
    "You have access to an MCP server with deferred tools hidden behind a BM25 tool search engine.\n"
    "The search engine indexes tool names, descriptions, and parameter names/descriptions, and returns up to 5 matching tools.\n"
    "To find the right tool for the user's request, write a natural-language search query (max 500 characters).\n"
    'Reply ONLY with valid JSON: {"query": "<your search query>"}.'
)

AGENT_QUERY_SYS_EN = (
    "You have access to an MCP server with deferred tools hidden behind a BM25 tool search engine.\n"
    "The search engine indexes English tool names, descriptions, and parameter names/descriptions, and returns up to 5 matching tools.\n"
    "To find the right tool for the user's request, write a natural-language search query in English (max 500 characters).\n"
    'Reply ONLY with valid JSON: {"query": "<your English search query>"}.'
)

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
    """Text indexed by Tool Search (name, title, description, parameter names/descriptions & enum values).

    Matches Anthropic's BM25 Tool Search indexing scope without double-counting the tool name.
    """
    parts = [
        tool.get("name", ""),
        tool.get("title", ""),
        tool.get("description", ""),
    ]
    params = tool.get("parameters") or (tool.get("inputSchema") or {}).get("properties") or {}
    for pk, pv in params.items():
        parts.append(pk)
        if isinstance(pv, dict):
            if pv.get("description"):
                parts.append(str(pv["description"]))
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


def load_queries(path: Path, model: str = "") -> dict[str, str]:
    """Load pre-recorded AI-written search queries from JSON or TSV (`task_id<TAB>query`)."""
    text = path.read_text(encoding="utf-8-sig")
    if path.suffix.lower() == ".json":
        raw = json.loads(text)
        if isinstance(raw, dict):
            if "queries" in raw and isinstance(raw["queries"], dict):
                qroot = raw["queries"]
                if model:
                    if model not in qroot:
                        raise SystemExit(f"Model {model!r} not found in {path} (available: {', '.join(qroot.keys())})")
                    return {str(k): str(v) for k, v in qroot[model].items()}
                # If values are strings, treat as direct id->query map; else pick first model
                first_v = next(iter(qroot.values()), "")
                if isinstance(first_v, dict):
                    first_k = next(iter(qroot.keys()))
                    return {str(k): str(v) for k, v in qroot[first_k].items()}
                return {str(k): str(v) for k, v in qroot.items()}
            if "frontier_queries" in raw and isinstance(raw["frontier_queries"], dict):
                qroot = raw["frontier_queries"]
                pick = model or next(iter(qroot.keys()))
                if pick not in qroot:
                    raise SystemExit(f"Model {pick!r} not found in {path} (available: {', '.join(qroot.keys())})")
                return {str(k): str(v) for k, v in qroot[pick].items()}
            if model and model in raw and isinstance(raw[model], dict):
                return {str(k): str(v) for k, v in raw[model].items()}
            return {str(k): str(v) for k, v in raw.items() if isinstance(v, str)}
        raise ValueError(f"Expected a JSON object in {path}")
    out = {}
    for no, line in enumerate(text.splitlines(), 1):
        if not line.strip() or line.startswith("#"):
            continue
        tid, sep, query = line.partition("\t")
        if not sep or not query.strip():
            raise ValueError(f"{path}:{no}: expected `task_id<TAB>search_query`")
        out[tid.strip()] = query.strip()
    return out


def generate_agent_query(model: str, prompt: str, english_hint: bool = False, base_url: str = OLLAMA_URL) -> str:
    """Ask a local Ollama model to write a Tool Search query for a user request."""
    sys_msg = AGENT_QUERY_SYS_EN if english_hint else AGENT_QUERY_SYS
    body = {
        "model": model,
        "messages": [
            {"role": "system", "content": sys_msg},
            {"role": "user", "content": f"User request:\n{prompt}"},
        ],
        "stream": False,
        "format": "json",
        "options": {"temperature": 0, "num_predict": 80, "num_ctx": 4096},
    }
    if "gemma4" in model or "qwen3" in model:
        body["think"] = False
    req = urllib.request.Request(
        f"{base_url}/api/chat",
        data=json.dumps(body).encode("utf-8"),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(req, timeout=120) as r:
        d = json.loads(r.read().decode("utf-8"))
    raw = ((d.get("message") or {}).get("content") or "").strip()
    try:
        obj = json.loads(raw)
        if isinstance(obj, dict) and obj.get("query"):
            return str(obj["query"]).strip()[:500]
    except Exception:
        pass
    m = re.search(r'"query"\s*:\s*"([^"]+)"', raw)
    return m.group(1).strip()[:500] if m else ""


def attach_queries(tasks: list[dict], queries_path: str = "", queries_model: str = "",
                   query_model: str = "", english_hint: bool = False) -> tuple[list[dict], str]:
    """Attach a `query` field to tasks from pre-recorded queries or live Ollama generation."""
    if queries_path and query_model:
        raise SystemExit("Use either --queries or --query-model, not both.")
    if queries_path:
        qmap = load_queries(Path(queries_path), model=queries_model)
        out = []
        missing = []
        for t in tasks:
            nt = dict(t)
            if t["id"] in qmap:
                nt["query"] = qmap[t["id"]]
            else:
                missing.append(t["id"])
                nt["query"] = t["prompt"]
            out.append(nt)
        if missing:
            print(f"Note: {len(missing)} task(s) had no entry in {queries_path} and fell back to raw prompt.", file=sys.stderr)
        src = f"recorded queries ({queries_model or Path(queries_path).name})"
        return out, src
    if query_model:
        out = []
        for t in tasks:
            nt = dict(t)
            nt["query"] = generate_agent_query(query_model, t["prompt"], english_hint=english_hint)
            out.append(nt)
        hint_s = " +en-hint" if english_hint else ""
        return out, f"live agent queries ({query_model}{hint_s})"
    return [dict(t) for t in tasks], "raw input lines"


def cmd_search_audit(args):
    _, tools = load_tools(Path(args.tools))
    tasks = load_tasks(Path(args.tasks))
    check_expected(tasks, tools, args.tools)
    tasks, q_src = attach_queries(
        tasks,
        queries_path=getattr(args, "queries", ""),
        queries_model=getattr(args, "queries_model", ""),
        query_model=getattr(args, "query_model", ""),
        english_hint=getattr(args, "english_hint", False),
    )
    if args.rewrites and Path(args.rewrites).exists():
        rw = json.loads(Path(args.rewrites).read_text(encoding="utf-8")).get("rewrites", {})
        tools = apply_rewrites(tools, rw)
    retriever = BM25Index(tools) if args.mode == "bm25" else EmbedIndex(tools, model=args.embed_model)
    hits = {"all": 0, "en": 0, "ja": 0}
    totals = {"all": 0, "en": 0, "ja": 0}
    misses = []
    for task in tasks:
        q = task.get("query") or task["prompt"]
        res = retriever.search(q, top_k=args.top_k)
        names = [t["name"] for t, _ in res]
        ok = task["expected_tool"] in names
        lang = task.get("lang", "en")
        totals["all"] += 1
        totals[lang] = totals.get(lang, 0) + 1
        if ok:
            hits["all"] += 1
            hits[lang] = hits.get(lang, 0) + 1
        else:
            misses.append((task["id"], task["expected_tool"], names[:3], q[:60]))
    rec_all = hits["all"] / totals["all"] if totals["all"] else 0.0
    print(f"Mode={args.mode} top_k={args.top_k} source={q_src} Recall@{args.top_k}: {hits['all']}/{totals['all']} ({rec_all*100:.1f}%)")
    for lg in ("en", "ja"):
        if totals.get(lg):
            print(f"  {lg}: {hits[lg]}/{totals[lg]} ({hits[lg]/totals[lg]*100:.1f}%)")
    if misses:
        print("Missed tasks:")
        for tid, exp, top3, q in misses:
            print(f"  {tid}: expected={exp} | top3={top3} | q={q}")
    if rec_all < args.fail_under:
        sys.exit(2)


def rank_of(results: list[tuple[dict, float]], name: str) -> int:
    """1-based rank, or 0 when the search did not return the tool at all."""
    for i, (t, _) in enumerate(results, 1):
        if t["name"] == name:
            return i
    return 0


def copied_terms(before: list[dict], after: list[dict], tasks: list[dict]) -> list[dict]:
    """Terms a rewrite added that also occur in the query/request it is scored on.

    A high share means the description was written from the test requests or queries, so the
    improvement says nothing about requests nobody has seen yet.
    """
    old = {t["name"]: set(tokenize(tool_index_text(t))) for t in before}
    new = {t["name"]: set(tokenize(tool_index_text(t))) for t in after}
    out = []
    for task in tasks:
        n = task["expected_tool"]
        added = new.get(n, set()) - old.get(n, set())
        q = set(tokenize(task.get("query") or task["prompt"]))
        if added and q:
            shared = added & q
            out.append({"id": task["id"], "tool": n, "shared": sorted(shared), "share_of_request": len(shared) / len(q)})
    return out


def compare_search(before: list[dict], after: list[dict], tasks: list[dict], make_index, top_k: int) -> list[dict]:
    """Rank of the expected tool before and after a change, for every query/request."""
    a, b = make_index(before), make_index(after)
    rows = []
    for task in tasks:
        n = task["expected_tool"]
        q = task.get("query") or task["prompt"]
        ra = rank_of(a.search(q, top_k=len(before)), n)
        rb = rank_of(b.search(q, top_k=len(after)), n)
        ina, inb = 0 < ra <= top_k, 0 < rb <= top_k
        state = "kept" if ina and inb else "lost" if ina else "gained" if inb else "missing"
        rows.append({"id": task["id"], "lang": task["lang"], "tool": n, "prompt": task["prompt"],
                     "query": q, "before": ra, "after": rb, "state": state})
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
    tasks, q_src = attach_queries(
        tasks,
        queries_path=getattr(args, "queries", ""),
        queries_model=getattr(args, "queries_model", ""),
        query_model=getattr(args, "query_model", ""),
        english_hint=getattr(args, "english_hint", False),
    )
    make = BM25Index if args.mode == "bm25" else (lambda ts: EmbedIndex(ts, model=args.embed_model))
    rows = compare_search(before, after, tasks, make, args.top_k)
    n = len(rows)
    count = Counter(r["state"] for r in rows)
    ok_a, ok_b = count["kept"] + count["lost"], count["kept"] + count["gained"]
    print(f"Found in top {args.top_k} ({args.mode}, {q_src}): {ok_a}/{n} -> {ok_b}/{n}")
    show = lambda r: str(r) if r else "none"
    for state, title in (("lost", "LOST (found before, not after)"), ("gained", "Gained"), ("missing", "Still not found")):
        part = [r for r in rows if r["state"] == state]
        if part:
            print(f"\n{title}: {len(part)}")
            limit = 15 if state == "missing" else len(part)
            for r in part[:limit]:
                print(f"  {r['id']}  {r['tool']}  rank {show(r['before'])} -> {show(r['after'])}  {r['query'][:70]}")
            if len(part) > limit:
                print(f"  ... and {len(part) - limit} more")
    copied = [c for c in copied_terms(before, after, tasks) if c["share_of_request"] >= 0.3]
    if copied:
        print(f"\nWARNING: in {len(copied)} query/request(s), 30% or more of the terms were added to the description by this change.")
        print("The description may have been written from these queries. Score it on queries written without seeing it.")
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
    # Matches tool_index_text(): name, title, description, parameter names/descriptions & enum values.
    compact_catalog = [
        {
            "name": t["name"],
            "title": t.get("title", ""),
            "description": t.get("description", ""),
            "input_schema_chars": t.get("input_schema_chars", 0),
            "full_snap_chars": t.get("full_snap_chars", 0),
            "params": list((t.get("parameters") or {}).keys()),
            "param_descs": [str(v.get("description") or "") for v in (t.get("parameters") or {}).values()
                            if isinstance(v, dict) and v.get("description")],
            "enums": [str(x) for v in (t.get("parameters") or {}).values()
                      if isinstance(v, dict) for x in v.get("enum") or []],
        }
        for t in tools_doc["tools"]
    ]
    heldout = heldout_report(tools_doc["tools"])
    if DEFAULT_EMBED_HELDOUT.is_file() and tools_doc == json.loads(DEFAULT_TOOLS.read_text(encoding="utf-8")):
        heldout["embedding"] = json.loads(DEFAULT_EMBED_HELDOUT.read_text(encoding="utf-8"))["summary"]
    agent_24 = json.loads(DEFAULT_AGENT_24.read_text(encoding="utf-8")) if DEFAULT_AGENT_24.is_file() else {}
    agent_192 = json.loads(DEFAULT_AGENT_192.read_text(encoding="utf-8")) if DEFAULT_AGENT_192.is_file() else {}
    # Keep HTML lightweight: omit raw 192x2 query map from inline JSON (full map is in data/agent_heldout_192.json)
    agent_192_slim = {k: v for k, v in agent_192.items() if k != "queries"}
    payload = {
        "source": tools_doc.get("source", {}),
        "total_input_schema_chars": tools_doc.get("total_input_schema_chars", 0),
        "total_full_snap_chars": tools_doc.get("total_full_snap_chars", 0),
        "results": results_doc,
        "tasks": tasks_doc["tasks"],
        "trials": trials,
        "catalog": compact_catalog,
        "heldout": heldout,
        "agent_24": agent_24,
        "agent_192": agent_192_slim,
    }
    blob = json.dumps(payload, ensure_ascii=False).replace("</", "<\\/")

    return f"""<!DOCTYPE html>
<html lang="ja">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width, initial-scale=1">
<title>Tool Pick Observatory — AIが検索語を書く実製品条件でのMCP遅延ロード実測</title>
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
  h3 {{ margin: 16px 0 8px; font-size: 1rem; color: #cbd5e1; }}
  .controls {{ display: flex; flex-wrap: wrap; gap: 10px; margin-bottom: 14px; align-items: center; }}
  select, input, textarea, button {{
    background: var(--panel2); color: var(--text); border: 1px solid var(--border);
    border-radius: 8px; padding: 8px 10px; font-size: 0.9rem; font-family: inherit;
  }}
  button {{ cursor: pointer; background: #2563eb; border-color: #3b82f6; font-weight: 600; }}
  button.sec {{ background: var(--panel2); border-color: var(--border); font-weight: 500; }}
  button:hover {{ opacity: 0.92; }}
  .grid {{ display: grid; grid-template-columns: repeat(auto-fit, minmax(230px, 1fr)); gap: 12px; margin-bottom: 14px; }}
  .card {{ background: var(--panel2); border: 1px solid var(--border); border-radius: 10px; padding: 12px; }}
  .card .k {{ color: var(--muted); font-size: 0.8rem; }}
  .card .v {{ font-size: 1.4rem; font-weight: 700; margin-top: 2px; }}
  .callout {{ background: rgba(251,191,36,0.08); border: 1px solid rgba(251,191,36,0.35); border-radius: 10px; padding: 12px 14px; margin: 12px 0; font-size: 0.9rem; }}
  table {{ width: 100%; border-collapse: collapse; font-size: 0.85rem; overflow-x: auto; display: block; }}
  th, td {{ text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--border); white-space: nowrap; }}
  th {{ color: var(--muted); font-weight: 600; }}
  .bar-wrap {{ display: flex; height: 14px; width: 160px; background: #0b1020; border-radius: 7px; overflow: hidden; border: 1px solid var(--border); }}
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
    <h1>Tool Pick Observatory — AIが検索語を書く実製品条件で、遅延ロードは何を落とすか</h1>
    <p class="sub">公式 GitHub MCP Server（158ツール）実定義を使い、AIが検索語を書く条件（BM25 / bge-m3 / 再検索 / 名前一覧）と旧来の生文検索を比較・回帰検査する観測所</p>
    <p style="margin:12px 0 0;"><a href="#own"><strong>自分のツールの説明文を、AIの検索語で変更前後に比べる</strong></a></p>
    <div class="badges" id="headerBadges"></div>
  </div>
</header>

<main class="wrap">
  <section>
    <h2>1. 要点（旧版「生文検索」からの訂正と、実製品条件で残る現象）</h2>
    <div class="callout">
      <strong>測り直しによる訂正：</strong> 初期版では利用者の依頼文（日本語を含む生文）をそのまま BM25 に入れており、「日本語依頼は 91.7% が検索未発見」「説明文に日本語を1文足すと初見の日本語で 6/24→20/24 に効く」と報告していました。
      しかし実際の製品（Anthropic <code>tool_search_tool_bm25</code>・Claude Code <code>ToolSearch</code>・OpenAI <code>tool_search</code>）では<strong>AI自身が検索語を書きます</strong>。その条件で公式158ツール（引数説明文まで索引する製品準拠BM25）を測り直したところ、<strong>フロンティアモデル（Claude Opus 5.6）は日本語依頼96件すべてに純英語クエリを書き、公式原文のまま 183/192（日本語 89/96）がTop-5に入りました。逆に説明文へ日本語を1文足すと BM25 の文書長ペナルティで 184→182/192 へ2件悪化（自爆脱落）しました。</strong>
    </div>
    <div class="grid" id="kpiGrid"></div>
    <p class="note">
      出典：<code>github/github-mcp-server</code> 公式 <code>__toolsnaps__</code>（commit <code id="srcCommit"></code>, MIT License）の158ユニークツール。
      索引範囲は製品仕様（Anthropic BM25 Tool Search）に合わせ、ツール名・タイトル・説明文・引数名・引数説明文・enum値を対象としています（旧版のツール名二重カウントと引数説明欠落も修正済み）。ブラウザ操作は完全ローカルで外部送信しません。
    </p>
  </section>

  <section>
    <h2>2. 実製品条件：AIが検索語を書いた初見192問と24問の実測</h2>
    <h3>2-A. 初見192問（英語96・日本語96）：生文検索 vs AI検索語（BM25 &amp; bge-m3、Top-5）</h3>
    <div id="agent192Box"></div>
    <h3>2-B. 元の24問（日英12対）：モデル規模・英語ヒント1行・再検索・ツール名一覧の差</h3>
    <div id="agent24Box"></div>
    <h3>2-C. AIが英語で検索語を書いても残る3つの構造的失敗と、再検索の落とし穴</h3>
    <div id="agentMissBox"></div>
  </section>

  <section>
    <h2>3. 対照データ：旧版「生文を直接検索器に入れた336試行」と失敗リプレイ</h2>
    <p class="note">下の336試行は、利用者の依頼文をそのまま検索器へ渡した初期対照実験（および全載せ15/60ツールのツール肥大比較）です。AIが検索語を書く実製品条件との差を見るための基準として残しています。</p>
    <div class="controls">
      <label>版：
        <select id="selVariant">
          <option value="baseline">ベースライン（公式原文のまま）</option>
          <option value="rewritten">説明文リライト後（24問を見て書いた介入版）</option>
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
    <p class="note">注：上の336試行では、当時の BM25 が0点のツールで5件枠を埋めていました（現行CLI・本頁の検索は0点を返しません）。また <code>rewritten</code> は採点対象の24問を見て書かれたため効果の証拠にはなりません。追加測定（qwen3.5:9b・公式原文・24問）：15ツール提示22/24、bge-m3上位5件23/24（<a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/trials_qwen35.jsonl">48試行ログ</a>）。</p>
    <div class="controls" style="margin-top:14px;">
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
    <div id="trialList" tabindex="0" style="max-height:520px;overflow:auto;"></div>
    <p class="note">
      一次ログ：
      <a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/agent_heldout_192.json">AI検索語・初見192問（Opus 5.6 / GPT-6.2-sol・BM25・bge-m3・再検索）</a> ／
      <a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/agent_queries_24.json">AI検索語・24問（4モデル・英語ヒント・名前一覧）</a> ／
      <a href="https://github.com/TroroOrosi/tool-pick-observatory/blob/main/data/trials.jsonl">旧・生文336試行（JSONL）</a>
    </p>
  </section>

  <section>
    <h2>4. ライブ実験台：AIが実際に書いた検索語で158ツール中の順位を試す（完全ローカル）</h2>
    <p class="note">公式158ツール（引数説明文まで含む製品準拠BM25）に対し、AIが実際に生成した検索語や自分の書き換え案で Top-5 に入るか落ちるかを即座に確かめられます。</p>
    <div class="controls" id="sbPresets"></div>
    <div class="split">
      <div>
        <label class="note">① 対象ツール（既存158ツールから選択）：</label><br>
        <select id="sbToolSelect" style="width:100%;margin:4px 0 8px;"></select>
        <label class="note">② ツール説明文（ここを書き換えて即再テスト。長文や日本語を足すと文書長ペナルティで落ちる現象も再現可能）：</label><br>
        <textarea id="sbDesc" rows="5" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note">③ AIが ToolSearch に投げる検索語（または依頼文）：</label><br>
        <input id="sbQuery" type="text" style="width:100%;margin:4px 0 8px;" value="add comment to pull request conversation">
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
    <h2>5. 自分のツールで試す：AIの検索語で説明文変更の回帰検査（外部送信なし）</h2>
    <p class="note">MCP Inspector 等で取った <code>tools/list</code> の JSON を貼り、<strong>AIが実際に ToolSearch に投げそうな検索語（英語キーワード等）</strong>と正解ツール名を1行ずつ書くと、変更前後で5位圏外に落ちる検索語（説明文の長文化や他ツールへの語彙かぶりによる回帰）を先頭に並べます。</p>
    <div class="split">
      <div>
        <label class="note" for="ownBefore">① 変更前の tools/list JSON</label>
        <textarea id="ownBefore" rows="7" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note" for="ownAfter">② 変更後の JSON（説明文を変えたツールだけでもよい。空なら変更前だけを調べる）</label>
        <textarea id="ownAfter" rows="4" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <label class="note" for="ownTasks">③ 1行に1つ：<code>ツール名: AIの検索語（または依頼文）</code></label>
        <textarea id="ownTasks" rows="5" class="mono" style="width:100%;margin:4px 0 8px;"></textarea>
        <div class="controls">
          <button id="ownRun" type="button">順位を比べる</button>
          <button id="ownSample" type="button" class="sec">例を入れる</button>
        </div>
      </div>
      <div id="ownOut" class="card" style="min-height:240px;"><span class="note">「例を入れる」を押すと、1つの説明文に別ツールの語彙を盛り込んだ結果、隣のツールがAIの検索語で5位→6位に落ちる例が動きます。</span></div>
    </div>
  </section>

  <section>
    <h2>6. 再現コマンド・先行研究・限界</h2>
    <pre class="mono" style="background:#080c18;padding:12px;border-radius:8px;overflow-x:auto;">git clone https://github.com/TroroOrosi/tool-pick-observatory.git
cd tool-pick-observatory
python -m unittest discover -s . -p "test_*.py" -v

# 保存済みのフロンティアAI検索語（Opus 5.6）を再生して、説明文変更の自爆回帰を再現（終了コード 2）
python -I toolpick.py compare --tasks data/tasks_heldout.json --queries data/agent_heldout_192.json --queries-model opus-5.6 --rewrites data/rewrites.json

# ローカル Ollama モデルに検索語を書かせて自作 tools/list の変更前後を回帰検査
python -I toolpick.py compare --before old.json --after new.json --tasks requests.tsv --query-model gemma4:e4b-it-qat --english-hint

# 固定の検索語 TSV（ツール名&lt;TAB&gt;AI検索語）で依存ゼロの高速CI検査
python -I toolpick.py compare --before old.json --after new.json --tasks queries.tsv</pre>
    <p class="note">
      <strong>近い先行研究と本観測の位置づけ：</strong>
      MCP-Zero（<a href="https://arxiv.org/abs/2506.01056">arXiv:2506.01056</a>）、Tool Retrieval Bridge（<a href="https://arxiv.org/abs/2604.07816">2604.07816</a>）、Completeness and Cost of Retrieval Structures（<a href="https://arxiv.org/abs/2610.41905">2610.41905</a>）、Tool Recommendation for Multi-Step Agents（<a href="https://arxiv.org/abs/2610.23707">2610.23707</a>）、Active Tool Discovery（<a href="https://arxiv.org/abs/2612.22756">2612.22756</a>）は、能動検索・クエリ書き換え・多段完備性を扱いますが、日英依頼でのAI検索語生成差と説明文改変（特に日本語追記のBM25文書長ペナルティ）による回帰は未検証でした。
    </p>
    <p class="note">
      <strong>限界の明記：</strong>
      ① 158ツールは <code>github/github-mcp-server</code> の <code>__toolsnaps__</code> 全集合（機能フラグ <code>_ff_</code> 付き7件と <code>issue_write</code>／<code>update_issue_*</code> 等の重複を含む）であり、既定設定の実サーバー単体 <code>tools/list</code> とは異なります。
      ② 検索器は Anthropic API 内部の非公開実装ではなく、引数説明文まで含む透明な標準 Okapi BM25（k1=1.5, b=0.75）および <code>bge-m3</code> です。
      ③ フロンティア2系統（Opus 5.6 / GPT-6.2-sol）のクエリ取得は 24〜48 問ごとのバッチ実行であり、完全な1問分離セッションとは条件が異なります（ローカル2モデルは1問1API呼び出しで独立実行）。
      ④ 再検索で挽回した17/18件はいずれも2回目クエリに公式ツール名（<code>add_issue_comment</code> 等）を含んでおり、モデルの事前学習に無い自作・社内 MCP サーバーでは同じ挽回は期待できません。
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
  const pdescs = t.param_descs || Object.values(props).map(p => (p && p.description) || "").filter(Boolean);
  const enums = t.enums || Object.values(props).flatMap(p => (p && p.enum) || []);
  return [t.name, t.title || "", t.description || "", ...params, ...pdescs, ...enums].join(" ");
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
    `初見192問 × AI検索語（Opus 5.6 / GPT-6.2-sol）`,
    `24問 × 4モデル（英語ヒント・再検索・名前一覧）`,
    `更新: ${{DATA.agent_192.generated_at_utc || DATA.results.generated_at_utc}}`
  ];
  document.getElementById("headerBadges").innerHTML = badges.map(b => `<span class="badge">${{esc(b)}}</span>`).join("");

  const b192 = DATA.agent_192.bm25_summary || {{}};
  const e192 = DATA.agent_192.embed_summary || {{}};
  const rawOff = b192.raw_prompt ? b192.raw_prompt.totals.official : 91;
  const opusOff = b192["opus-5.6"] ? b192["opus-5.6"].totals.official : 183;
  const opusEn = b192["opus-5.6"] ? b192["opus-5.6"].totals.en : 184;
  const opusJa = b192["opus-5.6"] ? b192["opus-5.6"].totals.en_ja : 182;
  const gptOff = b192["gpt-6.2-sol"] ? b192["gpt-6.2-sol"].totals.official : 184;
  const gptEmbJa = e192["gpt-6.2-sol"] ? `${{e192["gpt-6.2-sol"].totals.official}} → ${{e192["gpt-6.2-sol"].totals.en_ja}}` : "189 → 187";

  const kpis = [
    ["初見192問・公式BM25 Top-5（生文 → AI検索語）", `${{rawOff}}/192 → ${{opusOff}}/192`, "Opus 5.6（日本語96/96を純英語検索、正式名直書き0件）"],
    ["日本語1文追記の効果（Opus 5.6 / BM25）", `${{opusEn}}/192 → ${{opusJa}}/192 (-2)`, "旧・生文の+14件は幻。英語クエリで文書長ペナルティ自爆"],
    ["軽量モデルの日本語12問：英語検索ヒント1行の効果", "7/12 → 10/12", "gemma4:e4b-it-qat（説明文改変ゼロで純英語12/12化）"],
    ["埋め込み検索(bge-m3)でも日本語追記で後退", gptEmbJa, "GPT-6.2-sol 192問（gained 2 / lost 4）。Opus 5.6も182→181"],
    ["1回目BM25未発見18件の再検索挽回率（フロンティア）", "17/18件（黙誤選択 0）", "Opus 9/10・GPT 8/8挽回。ただし全17件が公式ツール名を記憶"],
    ["名前一覧提示（Claude Code型・24問）", "24/24 (100%)", "Opus 5.6 / GPT-6.2-sol ともに1ターン目で正解を直接指定"]
  ];
  document.getElementById("kpiGrid").innerHTML = kpis.map(([k,v,d]) =>
    `<div class="card"><div class="k">${{esc(k)}}</div><div class="v">${{esc(v)}}</div><div class="note">${{esc(d)}}</div></div>`
  ).join("");

  const selM = document.getElementById("selModel");
  for (const m of DATA.results.models) {{
    const o = document.createElement("option"); o.value = m; o.textContent = m; selM.appendChild(o);
  }}
}}

function renderAgentSections() {{
  const b = DATA.agent_192.bm25_summary || {{}};
  const e = DATA.agent_192.embed_summary || {{}};
  const rows192 = [
    ["旧・利用者の生文そのまま", "raw_prompt", "0/96", "0/192"],
    ["実製品・Claude Opus 5.6", "opus-5.6", "96/96 (100%)", "0/192 (0%)"],
    ["実製品・GPT-6.2-sol", "gpt-6.2-sol", "73/96 (23日英)", "90/192 (47%)"],
  ].map(([label, key, jaEn, exName]) => {{
    const bm = b[key]; const em = e[key];
    if (!bm || !em) return "";
    const g = bm.groups;
    const lost = (bm.lost_en_ja || []).length;
    return `<tr>
      <td><strong>${{esc(label)}}</strong></td>
      <td class="mono">${{esc(jaEn)}}</td>
      <td class="mono">${{esc(exName)}}</td>
      <td>${{g.rewritten_en.official}}→${{g.rewritten_en.en}}→<strong>${{g.rewritten_en.en_ja}}</strong>/24</td>
      <td>${{g.rewritten_ja.official}}→${{g.rewritten_ja.en}}→<strong>${{g.rewritten_ja.en_ja}}</strong>/24</td>
      <td>${{g.neighbour_ja.official}}/72</td>
      <td><strong>${{bm.totals.official}}→${{bm.totals.en}}→${{bm.totals.en_ja}}</strong>/192${{lost ? ` <span class="pill p-wrong_tool">喪失${{lost}}</span>` : ""}}</td>
      <td>${{em.totals.official}}→${{em.totals.en}}→${{em.totals.en_ja}}/192</td>
    </tr>`;
  }}).join("");

  document.getElementById("agent192Box").innerHTML = `
    <table>
      <thead>
        <tr>
          <th>検索語の生成元</th><th>日本語→純英語</th><th>正式ツール名直書き</th>
          <th>改変4ツール・英<br>(公式→英→英+日)</th><th>改変4ツール・日<br>(公式→英→英+日)</th>
          <th>隣接12ツール・日<br>(公式BM25)</th><th>BM25 合計<br>(公式→英→英+日)</th><th>bge-m3 合計<br>(公式→英→英+日)</th>
        </tr>
      </thead>
      <tbody>${{rows192}}</tbody>
    </table>
    <p class="note" style="margin-top:8px;">
      別解許容（同等ツール <code>add_comment_to_pending_review</code>・<code>add_issue_comment_reaction</code>・<code>create_issue</code> 等も正解に含める感度分析）でも Opus 5.6 は 185→186→184/192、GPT-6.2-sol は 185→188→189/192 で結論は変わりません。
      日本語1文追記による Opus 5.6 の2件脱落は <code>H036</code>（<code>create issue comment</code>, 5位→6位）と <code>H142</code>（<code>add pull request comment not review comment</code>, 5位→6位）。説明文のトークン長が 96→133 へ膨らみ BM25 文書長ペナルティで落ちました。
    </p>`;

  const a24 = DATA.agent_24 || {{}};
  const ln = a24.local_neutral || {{}};
  const le = a24.local_en_hint_ja12 || {{}};
  const g4 = ln["gemma4:e4b-it-qat"] || {{hits:{{en:11,ja:7}}, ja_pure_en:7}};
  const g4e = le["gemma4:e4b-it-qat"] || {{hits_ja:10, pure_en:12}};
  const q2 = ln["qwen2.5:latest"] || {{hits:{{en:10,ja:7}}, ja_pure_en:8}};
  const q2e = le["qwen2.5:latest"] || {{hits_ja:8, pure_en:12}};
  document.getElementById("agent24Box").innerHTML = `
    <table>
      <thead><tr><th>モデル / 条件（公式原文・製品準拠BM25 Top-5）</th><th>英語 (12)</th><th>日本語 (12)</th><th>合計 (24)</th><th>備考</th></tr></thead>
      <tbody>
        <tr><td>旧・利用者の生文そのまま</td><td>11/12</td><td><span class="pill p-missed_by_search">1/12 (8.3%)</span></td><td>12/24</td><td class="note">日本語依頼の91.7%が未発見に見えた旧基準</td></tr>
        <tr><td class="mono">gemma4:e4b-it-qat (中立プロンプト)</td><td>${{g4.hits.en}}/12</td><td>${{g4.hits.ja}}/12</td><td><strong>${{g4.hits.en+g4.hits.ja}}/24</strong></td><td class="note">日本語→純英語 ${{g4.ja_pure_en}}/12。残りは日本語クエリで0点脱落</td></tr>
        <tr><td class="mono">gemma4:e4b-it-qat (+英語検索ヒント1行)</td><td>${{g4.hits.en}}/12</td><td><span class="pill p-correct">${{g4e.hits_ja}}/12 (83.3%)</span></td><td><strong>${{g4.hits.en+g4e.hits_ja}}/24</strong></td><td class="note">説明文改変ゼロ。残る未発見は T01_ja(12位) と T06_ja(128位) のみ</td></tr>
        <tr><td class="mono">qwen2.5:latest (中立プロンプト)</td><td>${{q2.hits.en}}/12</td><td>${{q2.hits.ja}}/12</td><td><strong>${{q2.hits.en+q2.hits.ja}}/24</strong></td><td class="note">日本語→純英語 ${{q2.ja_pure_en}}/12</td></tr>
        <tr><td class="mono">qwen2.5:latest (+英語検索ヒント1行)</td><td>${{q2.hits.en}}/12</td><td>${{q2e.hits_ja}}/12 (66.7%)</td><td><strong>${{q2.hits.en+q2e.hits_ja}}/24</strong></td><td class="note">純英語12/12化。残る未発見は用語ズレ（PRコメント・secret scanning等）</td></tr>
        <tr><td class="mono">Claude Opus 5.6 (1回検索 → 再検索 / 名前一覧)</td><td>11/12 → <strong>12/12</strong></td><td><strong>12/12</strong></td><td><strong>23/24 → 24/24</strong></td><td class="note">唯一落ちた T01_en(7位) を再検索で2位挽回。名前一覧も24/24</td></tr>
        <tr><td class="mono">GPT-6.2-sol (1回検索 / 名前一覧)</td><td><strong>12/12</strong></td><td><strong>12/12</strong></td><td><strong>24/24</strong></td><td class="note">日英併記＋事前知識で1発24/24。名前一覧も24/24</td></tr>
      </tbody>
    </table>`;

  const retry = DATA.agent_192.retry_on_turn1_misses || {{}};
  const opMiss = (b["opus-5.6"] && b["opus-5.6"].miss_official) || [];
  const gpMiss = (b["gpt-6.2-sol"] && b["gpt-6.2-sol"].miss_official) || [];
  document.getElementById("agentMissBox").innerHTML = `
    <div class="grid">
      <div class="card">
        <div class="k">① 命名と用途のズレ（Naming-Use Gap）</div>
        <p class="note" style="color:var(--text);margin:6px 0 0;">PR通常会話欄コメントを担う <code>add_issue_comment</code>（名前に issue のみ）は、Opus 5.6（T01_en 7位・H022 7位・H125 10位）でも gemma4・qwen2.5（12位）でも1回目検索で脱落。ディレクトリ一覧を兼ねる <code>get_file_contents</code> は <code>list files in repository folder</code> で <strong>110位</strong> に落ちました。</p>
      </div>
      <div class="card">
        <div class="k">② 重複・細分化ツールによる押し出し</div>
        <p class="note" style="color:var(--text);margin:6px 0 0;"><code>issue_write</code> と <code>update_issue_labels</code> 等が同居するため、Opus 5.6 の <code>close issue and add label</code> は <strong>22位</strong>。GPT-6.2-sol が正式ツール名 <code>issue_write</code> そのものをクエリに含めた <code>H116</code> でも <strong>8位</strong> へ押し出されました。</p>
      </div>
      <div class="card">
        <div class="k">③ 再検索は事前知識に依存する</div>
        <p class="note" style="color:var(--text);margin:6px 0 0;">フロンティア2系統は1回目未発見18件（Opus ${{opMiss.length+1}}件・GPT ${{gpMiss.length}}件）で黙誤選択 <strong>0件</strong>、<strong>17/18件</strong> を再検索で挽回（H155は妥当な代替 <code>get_repository_tree</code> を選択）。ただし全17件の2回目クエリに公式ツール名が現れており、事前学習に無い自作MCPでは再現しません。</p>
      </div>
    </div>`;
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
  const loadTool = () => {{
    const t = DATA.catalog.find(x => x.name === sel.value);
    if (t) document.getElementById("sbDesc").value = t.description || "";
  }};
  const presets = [
    ["Opus 5.6: PR通常コメント (7位脱落)", "add_issue_comment", "add comment to pull request conversation"],
    ["GPT-6.2-sol: 正式名入り issue_write (8位脱落)", "issue_write", "GitHub issue_write close an issue and add bug and regression labels"],
    ["Opus 5.6: フォルダ一覧 (110位脱落)", "get_file_contents", "list files in repository folder"],
    ["gemma4:e4b: 漏洩キー確認 (128位脱落)", "list_secret_scanning_alerts", "check for accidentally committed API keys or credentials in repository"],
  ];
  const pBox = document.getElementById("sbPresets");
  pBox.innerHTML = `<span class="note">AI実測クエリ例：</span>` + presets.map((p, i) =>
    `<button type="button" class="sec" data-preset="${{i}}">${{esc(p[0])}}</button>`
  ).join("");
  pBox.querySelectorAll("button").forEach(btn => btn.addEventListener("click", () => {{
    const p = presets[Number(btn.dataset.preset)];
    sel.value = p[1];
    loadTool();
    document.getElementById("sbQuery").value = p[2];
    runSandbox();
  }}));

  sel.value = "add_issue_comment";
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
  const tokLen = tokenize(indexText(patched.find(t => t.name === targetName))).length;
  const status = pos > 0 && pos <= 5
    ? `<span class="pill p-correct">Top-5 発見 (現在 ${{pos}}位 / 158)</span>`
    : `<span class="pill p-missed_by_search">Top-5 圏外＝未発見（${{pos ? `現在 ${{pos}}位 / 158` : "検索語と共通する語が1つも無い"}}）</span>`;
  document.getElementById("sbResult").innerHTML = `
    <div style="margin-bottom:8px;">対象ツール <code>${{esc(targetName)}}</code>（索引トークン長 ${{tokLen}}）：${{status}}</div>
    <div class="k">BM25 検索 Top-5 候補（引数説明文込み）：</div>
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
      if (!m) throw new Error(`「ツール名: 検索語」の形で読めない行：${{l}}`);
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
      : `<div class="note">③にAIの検索語（または依頼文）を書くと順位が出ます。</div>`) + `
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
  const tasks = [["refund_payment", "void payment charge"], ["cancel_order", "cancel purchase before it ships"], ["cancel_subscription", "cancel customer subscription"], ["split_order", "split order two shipments"]];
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
renderAgentSections();
renderSummary();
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

    p_aud = sub.add_parser("search-audit", help="Audit Tool Search recall (missed rate) without LLM calls (or with AI queries)")
    p_aud.add_argument("--tools", default=str(DEFAULT_TOOLS))
    p_aud.add_argument("--tasks", default=str(DEFAULT_TASKS))
    p_aud.add_argument("--queries", default="", help="Recorded AI search queries JSON or id<TAB>query TSV")
    p_aud.add_argument("--queries-model", default="", help="Model key inside --queries JSON (e.g. opus-5.6)")
    p_aud.add_argument("--query-model", default="", help="Local Ollama model to write a search query per task")
    p_aud.add_argument("--english-hint", action="store_true", help="Instruct --query-model to write queries in English")
    p_aud.add_argument("--mode", choices=["bm25", "embed"], default="bm25")
    p_aud.add_argument("--embed-model", default="bge-m3:latest")
    p_aud.add_argument("--top-k", type=int, default=5)
    p_aud.add_argument("--rewrites", default="")
    p_aud.add_argument("--fail-under", type=float, default=0.0)
    p_aud.set_defaults(func=cmd_search_audit)

    p_cmp = sub.add_parser("compare", help="Compare search ranks before and after a description change; exit 2 if a query is lost")
    p_cmp.add_argument("--before", default=str(DEFAULT_TOOLS), help="tools/list JSON before the change")
    p_cmp.add_argument("--after", default="", help="tools/list JSON after the change")
    p_cmp.add_argument("--rewrites", default="", help="JSON of {tool_name: new description}, instead of --after")
    p_cmp.add_argument("--tasks", default=str(DEFAULT_TASKS), help="JSON, or text lines of tool_name<TAB>query_or_request")
    p_cmp.add_argument("--queries", default="", help="Recorded AI search queries JSON or id<TAB>query TSV to replay identically before/after")
    p_cmp.add_argument("--queries-model", default="", help="Model key inside --queries JSON (e.g. opus-5.6, gpt-6.2-sol)")
    p_cmp.add_argument("--query-model", default="", help="Local Ollama model to generate search queries from --tasks prompts")
    p_cmp.add_argument("--english-hint", action="store_true", help="Instruct --query-model to write queries in English")
    p_cmp.add_argument("--mode", choices=["bm25", "embed"], default="bm25")
    p_cmp.add_argument("--embed-model", default="bge-m3:latest")
    p_cmp.add_argument("--top-k", type=int, default=5)
    p_cmp.add_argument("--max-lost", type=int, default=0, help="exit 2 when more queries than this are lost")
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
