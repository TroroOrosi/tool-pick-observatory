"""Fetch and normalize official GitHub MCP Server tool snapshots into data/github_mcp_158.json.

Source: https://github.com/github/github-mcp-server (MIT License)
Pinned commit: abadc771cdadacb4de16dc59dd8faf748ee82ab6 (2026-12-23T23:36:15Z)
"""
import hashlib
import json
import tarfile
import urllib.request
from pathlib import Path

COMMIT = "abadc771cdadacb4de16dc59dd8faf748ee82ab6"
COMMIT_DATE = "2026-12-23T23:36:15Z"
REPO = "github/github-mcp-server"
TARBALL_URL = f"https://api.github.com/repos/{REPO}/tarball/{COMMIT}"


def normalize_from_tarball(tar_path: Path, out_path: Path) -> dict:
    raw_by_name = {}
    with tarfile.open(tar_path, "r:gz") as tf:
        for m in tf.getmembers():
            if "/pkg/github/__toolsnaps__/" in m.name and m.name.endswith(".snap"):
                fname = Path(m.name).name
                data = json.loads(tf.extractfile(m).read().decode("utf-8"))
                name = data.get("name", fname[:-5])
                # Prefer canonical <name>.snap over *_output.snap or *_actions.snap variants
                is_canonical = fname == f"{name}.snap"
                if name not in raw_by_name or is_canonical:
                    raw_by_name[name] = (fname, data)

    tools = []
    for name in sorted(raw_by_name):
        fname, d = raw_by_name[name]
        in_only = {k: d[k] for k in ("name", "description", "inputSchema", "annotations") if k in d}
        in_chars = len(json.dumps(in_only, ensure_ascii=False))
        full_chars = len(json.dumps(d, ensure_ascii=False))
        props = ((d.get("inputSchema") or {}).get("properties") or {})
        param_summary = {}
        for pk, pv in props.items():
            if isinstance(pv, dict):
                entry = {"type": pv.get("type", "")}
                if pv.get("description"):
                    entry["description"] = pv["description"]
                if pv.get("enum"):
                    entry["enum"] = pv["enum"]
                param_summary[pk] = entry
        tools.append({
            "name": name,
            "snap_file": fname,
            "title": ((d.get("annotations") or {}).get("title") or ""),
            "readOnlyHint": (d.get("annotations") or {}).get("readOnlyHint"),
            "description": d.get("description") or "",
            "required": (d.get("inputSchema") or {}).get("required") or [],
            "parameters": param_summary,
            "input_schema_chars": in_chars,
            "full_snap_chars": full_chars,
        })

    payload = {
        "source": {
            "repo": REPO,
            "commit": COMMIT,
            "commit_date": COMMIT_DATE,
            "license": "MIT License (Copyright (c) 2025 GitHub)",
            "url": f"https://github.com/{REPO}/tree/{COMMIT}/pkg/github/__toolsnaps__",
            "note": "Canonical <name>.snap per unique tool (8 variant snaps deduplicated).",
        },
        "tool_count": len(tools),
        "total_input_schema_chars": sum(t["input_schema_chars"] for t in tools),
        "total_full_snap_chars": sum(t["full_snap_chars"] for t in tools),
        "tools": tools,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(payload, ensure_ascii=False, indent=2) + "\n"
    out_path.write_text(text, encoding="utf-8", newline="\n")
    sha = hashlib.sha256(text.encode("utf-8")).hexdigest()
    print(f"Wrote {out_path} ({len(tools)} tools, sha256={sha[:16]}...)")
    return payload


if __name__ == "__main__":
    root = Path(__file__).resolve().parent.parent
    local_tar = Path("C:/Users/pupu_/formeia/work/20261224_122602_見渡す/fetch_mcp/gh_mcp.tar.gz")
    if not local_tar.exists():
        local_tar = root / "tmp_gh_mcp.tar.gz"
        req = urllib.request.Request(TARBALL_URL, headers={"User-Agent": "tool-pick-observatory"})
        with urllib.request.urlopen(req, timeout=60) as r:
            local_tar.write_bytes(r.read())
    normalize_from_tarball(local_tar, root / "data" / "github_mcp_158.json")
