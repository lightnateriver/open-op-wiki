#!/usr/bin/env python3
# SPDX-License-Identifier: Apache-2.0
"""Mandatory Knowledge-Base Query & Round-Citation Gate (`wiki_gate.py`).

Enforces pre-experiment literature lookup against the bundled `wiki/` general laws
and automatically appends `tool_kb_profile_v1` JSONL spans (with `fcntl.flock`)
whenever `INFER_RSI_PROFILE_LOG` is set. 100% Python stdlib, zero external deps.

  1. `--query "<keywords>"`: searches `wiki/**/*.md`, prints top-K docs, and logs
     a `tool_kb_profile_v1` span with `tool_name="wiki_gate"` and matched `kb_docs`.
  2. `--log-round --round R1 --hypothesis "..." --cited doc1,doc2 --out ...`:
     validates cited docs exist under `wiki/`, appends a tamper-evident citation
     record, and logs a `tool_kb_profile_v1` span with `outcome_tag="cited"`.
  3. `--verify-log <path> [--min-rounds 1]`: audits the citation log.
"""
from __future__ import annotations

import argparse
from datetime import datetime, timezone
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys
import time
from typing import Any, Sequence
import uuid

try:
    import fcntl
except ImportError:  # pragma: no cover - non-POSIX fallback
    fcntl = None  # type: ignore[assignment]

_ASCII_WORD_RE = re.compile(r"[a-z0-9_+]{2,}", re.IGNORECASE)
_CJK_SEQ_RE = re.compile(r"[\u4e00-\u9fff]+")

PROFILE_SCHEMA_VERSION = "tool_kb_profile_v1"
ENV_PROFILE_LOG = "INFER_RSI_PROFILE_LOG"
ENV_ACTOR_MODEL = "INFER_RSI_ACTOR_MODEL"
ENV_ACTOR_ROLE = "INFER_RSI_ACTOR_ROLE"
ENV_TRACK = "INFER_RSI_TRACK"


def _utc_now_iso() -> str:
    return datetime.now(timezone.utc).replace(microsecond=0).isoformat().replace("+00:00", "Z")


def _args_fingerprint(tokens: Sequence[str]) -> str:
    if not tokens:
        return "empty"
    norm = [("<path>" if ("/" in str(t) or "\\" in str(t)) else str(t)[:48]) for t in tokens]
    return hashlib.sha256("\x1f".join(norm).encode("utf-8")).hexdigest()[:12]


def _emit_profile_span(
    *,
    subcommand: str,
    kb_docs: Sequence[str],
    duration_ms: float,
    exit_code: int,
    outcome_tag: str,
    error_class: str = "",
    artifact_out: str = "",
    args_tokens: Sequence[str] = (),
) -> None:
    raw = os.environ.get(ENV_PROFILE_LOG, "").strip()
    if not raw:
        return
    target = Path(raw).expanduser()
    rec: dict[str, Any] = {
        "schema": PROFILE_SCHEMA_VERSION,
        "event_type": "tool",
        "trace_id": uuid.uuid4().hex[:16],
        "ts_utc": _utc_now_iso(),
        "actor_model": os.environ.get(ENV_ACTOR_MODEL, "unknown") or "unknown",
        "actor_role": os.environ.get(ENV_ACTOR_ROLE, "agent") or "agent",
        "track": os.environ.get(ENV_TRACK, "default") or "default",
        "tool_name": "wiki_gate",
        "subcommand": subcommand,
        "kb_docs": [str(d).strip() for d in kb_docs if str(d).strip()],
        "duration_ms": round(max(0.0, float(duration_ms)), 3),
        "exit_code": int(exit_code),
        "error_class": str(error_class).strip(),
        "args_fingerprint": _args_fingerprint(args_tokens),
        "artifact_out": str(artifact_out).strip(),
        "outcome_tag": str(outcome_tag).strip(),
    }
    target.parent.mkdir(parents=True, exist_ok=True)
    line = json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n"
    with target.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(line)
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)


def _default_wiki_dir() -> Path:
    return Path(__file__).resolve().parent.parent / "wiki"


def _tokenize(text: str) -> list[str]:
    low = text.lower()
    tokens = _ASCII_WORD_RE.findall(low)
    for seq in _CJK_SEQ_RE.findall(low):
        if len(seq) == 1:
            tokens.append(seq)
        else:
            for i in range(len(seq) - 1):
                tokens.append(seq[i : i + 2])
    return tokens


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as fh:
        for chunk in iter(lambda: fh.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def _load_wiki_docs(wiki_dir: Path) -> list[tuple[str, str, list[str]]]:
    docs: list[tuple[str, str, list[str]]] = []
    for md in sorted(wiki_dir.rglob("*.md")):
        rel = str(md.relative_to(wiki_dir)).replace("\\", "/")
        body = md.read_text(encoding="utf-8", errors="replace")
        docs.append((rel, body, _tokenize(rel + "\n" + body)))
    return docs


def _best_snippet(body: str, query_tokens: set[str], max_chars: int = 360) -> str:
    lines = [ln.strip() for ln in body.splitlines() if ln.strip() and not ln.strip().startswith("---")]
    best_idx = 0
    best_hits = -1
    for idx, ln in enumerate(lines):
        hits = len(set(_tokenize(ln)) & query_tokens)
        if hits > best_hits:
            best_hits = hits
            best_idx = idx
    window = " | ".join(lines[best_idx : best_idx + 3])
    return window[:max_chars] + ("..." if len(window) > max_chars else "")


def run_query(wiki_dir: Path, query: str, top_k: int = 3) -> int:
    t0 = time.perf_counter()
    q_tokens = _tokenize(query)
    if not q_tokens:
        print("[WIKI_GATE] Empty query.", file=sys.stderr)
        _emit_profile_span(subcommand="query", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=2, outcome_tag="error", error_class="EmptyQuery", args_tokens=["query"])
        return 2
    docs = _load_wiki_docs(wiki_dir)
    if not docs:
        print(f"[WIKI_GATE] No markdown docs found under {wiki_dir}", file=sys.stderr)
        _emit_profile_span(subcommand="query", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=2, outcome_tag="error", error_class="NoWikiDocs", args_tokens=["query", query])
        return 2

    df: dict[str, int] = {}
    for _, _, toks in docs:
        for t in set(toks):
            df[t] = df.get(t, 0) + 1
    n_docs = len(docs)
    q_set = set(q_tokens)

    scored: list[tuple[float, str, str]] = []
    for rel, body, toks in docs:
        tf: dict[str, int] = {}
        for t in toks:
            if t in q_set:
                tf[t] = tf.get(t, 0) + 1
        if not tf:
            continue
        score = 0.0
        for t, cnt in tf.items():
            idf = math.log((n_docs + 1.0) / (df.get(t, 0) + 1.0)) + 1.0
            score += (1.0 + math.log(cnt)) * idf
        title_bonus = len(set(_tokenize(rel)) & q_set) * 2.5
        scored.append((score + title_bonus, rel, body))

    scored.sort(key=lambda x: (-x[0], x[1]))
    top_docs = [rel for _, rel, _ in scored[:top_k]]
    if not scored:
        print(f"[WIKI_GATE] No matches for query={query!r}. Try broader hardware/bottleneck terms.")
        _emit_profile_span(subcommand="query", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=0, outcome_tag="ok", args_tokens=["query", query])
        return 0

    print(f"[WIKI_GATE] Query={query!r} | Top-{len(top_docs)} of {len(docs)} wiki docs:")
    for rank, (sc, rel, body) in enumerate(scored[:top_k], start=1):
        snip = _best_snippet(body, q_set)
        print(f"  {rank}. {rel} (score={sc:.2f})")
        print(f"     {snip}")
    _emit_profile_span(subcommand="query", kb_docs=top_docs, duration_ms=(time.perf_counter() - t0) * 1000.0,
                       exit_code=0, outcome_tag="ok", args_tokens=["query", query, str(top_k)])
    return 0


def _resolve_cited_doc(wiki_dir: Path, raw: str) -> tuple[str, Path] | None:
    cleaned = raw.strip().replace("\\", "/")
    if cleaned.startswith("wiki/"):
        cleaned = cleaned[5:]
    cand = (wiki_dir / cleaned).resolve()
    wiki_root = wiki_dir.resolve()
    try:
        cand.relative_to(wiki_root)
    except ValueError:
        return None
    if cand.is_file() and cand.suffix == ".md":
        return str(cand.relative_to(wiki_root)).replace("\\", "/"), cand
    return None


def run_log_round(
    wiki_dir: Path,
    *,
    round_id: str,
    hypothesis: str,
    cited_raw: str,
    out_path: Path,
    query: str = "",
) -> int:
    t0 = time.perf_counter()
    if not round_id.strip():
        print("[WIKI_GATE_FAIL] --round must be non-empty.", file=sys.stderr)
        _emit_profile_span(subcommand="cite", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=1, outcome_tag="error", error_class="EmptyRound", artifact_out=str(out_path))
        return 1
    if len(hypothesis.strip()) < 10:
        print("[WIKI_GATE_FAIL] --hypothesis must be at least 10 characters.", file=sys.stderr)
        _emit_profile_span(subcommand="cite", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=1, outcome_tag="error", error_class="ShortHypothesis", artifact_out=str(out_path))
        return 1
    raw_items = [x.strip() for x in (cited_raw or "").split(",") if x.strip()]
    if not raw_items:
        print("[WIKI_GATE_FAIL] --cited must list at least one wiki doc (e.g. hardware/ascend-910c.md).", file=sys.stderr)
        _emit_profile_span(subcommand="cite", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=1, outcome_tag="error", error_class="MissingCitation", artifact_out=str(out_path))
        return 1

    resolved: list[str] = []
    hashes: dict[str, str] = {}
    for item in raw_items:
        res = _resolve_cited_doc(wiki_dir, item)
        if res is None:
            print(f"[WIKI_GATE_FAIL] Cited doc not found inside wiki/: {item!r}", file=sys.stderr)
            _emit_profile_span(subcommand="cite", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                               exit_code=1, outcome_tag="error", error_class="UnknownWikiDoc", artifact_out=str(out_path))
            return 1
        rel, full = res
        if rel not in hashes:
            resolved.append(rel)
            hashes[rel] = _sha256_file(full)[:16]

    rec: dict[str, Any] = {
        "timestamp_utc": _utc_now_iso(),
        "round": round_id.strip(),
        "query": query.strip(),
        "hypothesis": hypothesis.strip(),
        "cited_docs": resolved,
        "cited_sha256_prefix": hashes,
    }
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("a", encoding="utf-8") as fh:
        if fcntl is not None:
            fcntl.flock(fh.fileno(), fcntl.LOCK_EX)
        try:
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            fh.flush()
        finally:
            if fcntl is not None:
                fcntl.flock(fh.fileno(), fcntl.LOCK_UN)
    print(f"[WIKI_GATE_OK] Logged round={rec['round']} cited={resolved} -> {out_path}")
    _emit_profile_span(subcommand="cite", kb_docs=resolved, duration_ms=(time.perf_counter() - t0) * 1000.0,
                       exit_code=0, outcome_tag="cited", artifact_out=str(out_path),
                       args_tokens=["log-round", round_id.strip(), *resolved])
    return 0


def run_verify_log(wiki_dir: Path, log_path: Path, min_rounds: int = 1) -> int:
    t0 = time.perf_counter()
    if not log_path.is_file():
        print(f"[WIKI_GATE_FAIL] Missing citation log: {log_path}", file=sys.stderr)
        _emit_profile_span(subcommand="verify_log", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                           exit_code=1, outcome_tag="error", error_class="MissingLog", artifact_out=str(log_path))
        return 1
    valid = 0
    seen_docs: list[str] = []
    for idx, line in enumerate(log_path.read_text(encoding="utf-8").splitlines(), start=1):
        if not line.strip():
            continue
        try:
            rec = json.loads(line)
        except json.JSONDecodeError as exc:
            print(f"[WIKI_GATE_FAIL] Line {idx} invalid JSON: {exc}", file=sys.stderr)
            _emit_profile_span(subcommand="verify_log", kb_docs=(), duration_ms=(time.perf_counter() - t0) * 1000.0,
                               exit_code=1, outcome_tag="error", error_class="JSONDecodeError", artifact_out=str(log_path))
            return 1
        cited = rec.get("cited_docs") or []
        if not rec.get("round") or not rec.get("hypothesis") or not cited:
            print(f"[WIKI_GATE_FAIL] Line {idx} missing round/hypothesis/cited_docs.", file=sys.stderr)
            return 1
        for doc in cited:
            if _resolve_cited_doc(wiki_dir, str(doc)) is None:
                print(f"[WIKI_GATE_FAIL] Line {idx} references non-existent wiki doc: {doc!r}", file=sys.stderr)
                return 1
            if str(doc) not in seen_docs:
                seen_docs.append(str(doc))
        valid += 1
    if valid < min_rounds:
        print(f"[WIKI_GATE_FAIL] Found {valid} valid round citations (< required {min_rounds}).", file=sys.stderr)
        return 1
    print(f"[WIKI_GATE_OK] Verified {valid} valid round citation(s) in {log_path}")
    _emit_profile_span(subcommand="verify_log", kb_docs=seen_docs, duration_ms=(time.perf_counter() - t0) * 1000.0,
                       exit_code=0, outcome_tag="ok", artifact_out=str(log_path),
                       args_tokens=["verify-log", str(min_rounds)])
    return 0


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description="Mandatory knowledge-base query & citation gate.")
    p.add_argument("--wiki-dir", type=Path, default=_default_wiki_dir(), help="Path to wiki/ directory")
    p.add_argument("--query", default=None, help="Search keywords across wiki/")
    p.add_argument("--top-k", type=int, default=3, help="Number of top docs to display (default 3)")
    p.add_argument("--log-round", action="store_true", help="Append a validated round citation record")
    p.add_argument("--round", dest="round_id", default="", help="Round identifier (e.g. R1)")
    p.add_argument("--hypothesis", default="", help="Experiment hypothesis grounded in cited wiki docs")
    p.add_argument("--cited", default="", help="Comma-separated wiki doc paths (e.g. hardware/ascend-910c.md)")
    p.add_argument("--out", type=Path, default=Path(".wiki_citations.jsonl"), help="Output JSONL log path")
    p.add_argument("--verify-log", type=Path, default=None, help="Verify an existing citation JSONL file")
    p.add_argument("--min-rounds", type=int, default=1, help="Minimum valid rounds for --verify-log")
    args = p.parse_args(argv)

    if args.verify_log is not None:
        return run_verify_log(args.wiki_dir, args.verify_log, min_rounds=args.min_rounds)
    if args.log_round:
        return run_log_round(
            args.wiki_dir,
            round_id=args.round_id,
            hypothesis=args.hypothesis,
            cited_raw=args.cited,
            out_path=args.out,
            query=args.query or "",
        )
    if args.query:
        return run_query(args.wiki_dir, args.query, top_k=args.top_k)
    p.print_help()
    return 2


if __name__ == "__main__":
    raise SystemExit(main())
