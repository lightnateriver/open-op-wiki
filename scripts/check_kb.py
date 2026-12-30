#!/usr/bin/env python3
"""Zero-dependency structural linter for open-op-wiki.

Checks:
1. Required YAML frontmatter fields and enum values for all managed Markdown docs.
2. Valid model_arch, accelerator, chip, and interconnect values when specified.
3. Anti-hallucination provenance gate: wiki/ L1-L3 docs marked status=verified must cite
   non-empty sources or link to a case/raw file.
4. Presence of a '何时别用' / 'When NOT to use' / '无收益' section in L1-L3 technique docs.
5. No broken local Markdown links in index.md and cases/index.md (and linked sub-indexes).
6. No orphan managed docs missing from index.md (or linked sub-indexes) / cases/index.md.
7. Freshness warning for non-concept, non-hardware, non-deprecated docs older than 180 days.
8. Hardware profile cards (wiki/hardware/) must not specify model_arch.
9. Root index.md must not link individual L4 case files (cases/*.md except cases/index.md).
10. No leftover Git merge conflict markers in managed docs or top-level governance/index files.
"""

from __future__ import annotations

import datetime as dt
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

VALID_DOMAINS = {"concepts", "inference", "data-pipeline", "system", "hardware"}
VALID_GRANULARITIES = {"L0", "L1", "L2", "L3", "L4", "concept", "hardware"}
VALID_STATUSES = {"verified", "seed", "hypothesis", "deprecated"}
VALID_OUTCOMES = {"success", "partial", "no-gain", "failed", "reverted"}
VALID_ARCHES = {"dense", "moe", "vlm", "diffusion", "audio", "data-only", "any"}
VALID_ACCELS = {"gpu", "npu", "cpu", "any"}
VALID_INTERCONNECTS = {
    "single-card",
    "pcie",
    "nvlink",
    "hccs",
    "roce",
    "ib",
    "numa",
    "any",
}
MANAGED_DIRS = ("playbooks", "wiki", "cases")
EXCLUDED_FILENAMES = {"index.md", "README.md"}

MD_LINK_RE = re.compile(r"\[[^\]]+\]\(([^)]+)\)")
DATE_RE = re.compile(r"^\d{4}-\d{2}-\d{2}$")
CHIP_TAG_RE = re.compile(r"^[a-z0-9][a-z0-9-]*$")
NOT_TO_USE_RE = re.compile(
    r"^##+\s+.*(何时别用|When\s+NOT\s+to\s+use|无收益|No-Gain|副作用|反例)",
    re.IGNORECASE | re.MULTILINE,
)
EVIDENCE_LINK_RE = re.compile(r"\((?:\.\./)*(?:cases|raw)/[^)]+\.md\)")
CONFLICT_START_RE = re.compile(r"^<{7}(?:\s|$)")
CONFLICT_MID_RE = re.compile(r"^={7}$")
CONFLICT_END_RE = re.compile(r"^>{7}(?:\s|$)")
FENCE_RE = re.compile(r"^\s*(`{3,}|~{3,})")


def find_conflict_markers(text: str) -> list[tuple[int, str]]:
    """Detect leftover Git merge conflict markers outside fenced code blocks."""
    hits: list[tuple[int, str]] = []
    in_fence = False
    fence_char = ""
    fence_len = 0
    for idx, line in enumerate(text.splitlines(), 1):
        m = FENCE_RE.match(line)
        if m:
            token = m.group(1)
            if not in_fence:
                in_fence = True
                fence_char = token[0]
                fence_len = len(token)
            elif token[0] == fence_char and len(token) >= fence_len:
                in_fence = False
            continue
        if in_fence:
            continue
        if CONFLICT_START_RE.match(line) or CONFLICT_MID_RE.match(line) or CONFLICT_END_RE.match(line):
            hits.append((idx, line.strip()))
    return hits


def _strip_yaml_comment(val: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(val):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            if idx == 0 or val[idx - 1].isspace():
                return val[:idx].strip()
    return val.strip()


def _unquote(val: str) -> str:
    val = val.strip()
    if len(val) >= 2 and val[0] == val[-1] and val[0] in {"'", '"'}:
        return val[1:-1]
    return val


def parse_frontmatter(text: str) -> tuple[dict[str, str] | None, str]:
    """Parse flat and multiline-list YAML frontmatter without third-party packages."""
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return None, text
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return None, text

    meta: dict[str, str] = {}
    current_list_key: str | None = None
    list_buffers: dict[str, list[str]] = {}

    for raw in lines[1:end_idx]:
        stripped = raw.strip()
        if not stripped or stripped.startswith("#"):
            continue
        if current_list_key is not None and stripped.startswith("-") and (
            len(stripped) == 1 or stripped[1].isspace()
        ):
            item = _unquote(_strip_yaml_comment(stripped[1:]))
            if item:
                list_buffers[current_list_key].append(item)
            continue

        current_list_key = None
        if ":" not in raw:
            continue
        key, val = raw.split(":", 1)
        key = key.strip()
        val = _strip_yaml_comment(val)
        if not val:
            current_list_key = key
            list_buffers[key] = []
            meta[key] = ""
        else:
            meta[key] = _unquote(val)

    for key, items in list_buffers.items():
        if items:
            meta[key] = "[" + ", ".join(items) + "]"

    body = "\n".join(lines[end_idx + 1 :])
    return meta, body


def parse_list_field(raw: str) -> list[str]:
    if not raw:
        return []
    cleaned = raw.strip()
    if cleaned.startswith("[") and cleaned.endswith("]"):
        cleaned = cleaned[1:-1]
    items = []
    for part in cleaned.split(","):
        p = part.strip().strip("'\"")
        if p:
            items.append(p)
    return items


def extract_local_md_links(md_path: Path) -> list[Path]:
    """Return resolved local .md paths linked from md_path."""
    text = md_path.read_text(encoding="utf-8")
    text = re.sub(r"<!--.*?-->", "", text, flags=re.DOTALL)
    links: list[Path] = []
    for target in MD_LINK_RE.findall(text):
        target = target.strip()
        if not target or target.startswith(("http://", "https://", "#", "mailto:")):
            continue
        target_no_anchor = target.split("#", 1)[0]
        if not target_no_anchor.endswith(".md"):
            continue
        links.append((md_path.parent / target_no_anchor).resolve())
    return links


def collect_index_graph(entry_index: Path, errors: list[str]) -> set[Path]:
    """Follow index.md and any linked sub-index.md files, reporting dead links."""
    visited_indexes: set[Path] = set()
    reachable_docs: set[Path] = set()
    queue = [entry_index.resolve()]

    while queue:
        idx = queue.pop(0)
        if idx in visited_indexes:
            continue
        visited_indexes.add(idx)
        if not idx.exists():
            errors.append(f"Missing index file: {idx.relative_to(ROOT)}")
            continue
        for target in extract_local_md_links(idx):
            try:
                rel = target.relative_to(ROOT)
            except ValueError:
                continue
            if not target.exists():
                errors.append(f"Dead link in {idx.relative_to(ROOT)} -> {rel}")
                continue
            reachable_docs.add(target)
            if target.name == "index.md" and target not in visited_indexes:
                queue.append(target)

    return reachable_docs


def main() -> int:
    errors: list[str] = []
    warnings: list[str] = []
    status_counts: dict[str, int] = {}
    outcome_counts: dict[str, int] = {}
    today = dt.date.today()

    root_index = ROOT / "index.md"
    cases_index = ROOT / "cases" / "index.md"
    reachable = collect_index_graph(root_index, errors)
    cases_reachable = collect_index_graph(cases_index, errors) if cases_index.exists() else set()

    if root_index.exists():
        for target in extract_local_md_links(root_index):
            try:
                rel_target = target.relative_to(ROOT).as_posix()
            except ValueError:
                continue
            if rel_target.startswith("cases/") and rel_target != "cases/index.md":
                errors.append(
                    f"index.md: do not link individual L4 case '{rel_target}' directly "
                    f"(register individual cases in cases/index.md only)"
                )

    for top_doc in ("README.md", "AGENTS.md", "index.md", "log.md", "cases/index.md"):
        p = ROOT / top_doc
        if p.exists():
            for line_no, marker in find_conflict_markers(p.read_text(encoding="utf-8")):
                errors.append(f"{top_doc}:{line_no}: leftover Git merge conflict marker '{marker}'")

    managed_files: list[Path] = []
    for folder in MANAGED_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.md")):
            if path.name in EXCLUDED_FILENAMES:
                continue
            managed_files.append(path)

    for path in managed_files:
        rel = path.relative_to(ROOT).as_posix()
        text = path.read_text(encoding="utf-8")
        for line_no, marker in find_conflict_markers(text):
            errors.append(f"{rel}:{line_no}: leftover Git merge conflict marker '{marker}'")
        meta, body = parse_frontmatter(text)
        if meta is None:
            errors.append(f"{rel}: missing YAML frontmatter")
            continue

        for req in ("title", "domain", "granularity", "status", "updated"):
            if not meta.get(req):
                errors.append(f"{rel}: missing required frontmatter field '{req}'")

        domain = meta.get("domain", "")
        if domain and domain not in VALID_DOMAINS:
            errors.append(f"{rel}: invalid domain '{domain}' (expected one of {sorted(VALID_DOMAINS)})")

        granularity = meta.get("granularity", "")
        if granularity and granularity not in VALID_GRANULARITIES:
            errors.append(
                f"{rel}: invalid granularity '{granularity}' (expected one of {sorted(VALID_GRANULARITIES)})"
            )

        status = meta.get("status", "")
        if status:
            if status not in VALID_STATUSES:
                errors.append(
                    f"{rel}: invalid status '{status}' (expected one of {sorted(VALID_STATUSES)})"
                )
            else:
                status_counts[status] = status_counts.get(status, 0) + 1

        if (
            rel.startswith("wiki/hardware/")
            or domain == "hardware"
            or granularity == "hardware"
        ) and meta.get("model_arch"):
            errors.append(
                f"{rel}: hardware profile card must not specify 'model_arch' "
                f"(hardware cards are model-agnostic)"
            )

        for arch in parse_list_field(meta.get("model_arch", "")):
            if arch.lower() not in VALID_ARCHES:
                errors.append(
                    f"{rel}: invalid model_arch '{arch}' (expected one of {sorted(VALID_ARCHES)})"
                )

        for accel in parse_list_field(meta.get("accelerator", "")):
            if accel.lower() not in VALID_ACCELS:
                errors.append(
                    f"{rel}: invalid accelerator '{accel}' (expected one of {sorted(VALID_ACCELS)})"
                )

        for chip in parse_list_field(meta.get("chip", "")):
            if not CHIP_TAG_RE.match(chip):
                errors.append(
                    f"{rel}: invalid chip tag '{chip}' (must be lowercase alphanumeric/hyphen, e.g. 910b, h100, arm64)"
                )

        for ic in parse_list_field(meta.get("interconnect", "")):
            if ic.lower() not in VALID_INTERCONNECTS:
                errors.append(
                    f"{rel}: invalid interconnect '{ic}' (expected one of {sorted(VALID_INTERCONNECTS)})"
                )

        updated = meta.get("updated", "")
        if updated:
            if not DATE_RE.match(updated):
                errors.append(f"{rel}: invalid 'updated' date '{updated}' (expected YYYY-MM-DD)")
            else:
                try:
                    u_date = dt.date.fromisoformat(updated)
                    age_days = (today - u_date).days
                    if age_days > 180 and granularity not in {"concept", "hardware"} and status != "deprecated":
                        warnings.append(
                            f"{rel}: last updated {age_days} days ago ({updated}); review for staleness"
                        )
                except ValueError:
                    errors.append(f"{rel}: non-existent calendar date '{updated}'")

        if rel.startswith("cases/"):
            for req in ("hardware", "stack", "outcome"):
                if not meta.get(req):
                    errors.append(f"{rel}: case doc missing required field '{req}'")
            outcome = meta.get("outcome", "")
            if outcome:
                if outcome not in VALID_OUTCOMES:
                    errors.append(
                        f"{rel}: invalid outcome '{outcome}' (expected one of {sorted(VALID_OUTCOMES)})"
                    )
                else:
                    outcome_counts[outcome] = outcome_counts.get(outcome, 0) + 1
            if path.resolve() not in cases_reachable:
                errors.append(f"{rel}: orphan case not linked in cases/index.md")
        else:
            if path.resolve() not in reachable:
                errors.append(f"{rel}: orphan doc not linked in index.md (or any linked sub-index)")

        if granularity in {"L1", "L2", "L3"} and not NOT_TO_USE_RE.search(body):
            errors.append(
                f"{rel}: L1-L3 optimization doc must include a '何时别用与无收益场景 / When NOT to use' section"
            )

        if rel.startswith("wiki/") and granularity in {"L1", "L2", "L3"} and status == "verified":
            sources_list = parse_list_field(meta.get("sources", ""))
            has_evidence_link = bool(EVIDENCE_LINK_RE.search(body))
            if not sources_list and not has_evidence_link:
                errors.append(
                    f"{rel}: status=verified L1-L3 wiki doc must cite non-empty 'sources' "
                    f"or link to a case/raw provenance doc (anti-hallucination gate)"
                )

    print(f"open-op-wiki check summary: {len(managed_files)} managed doc(s) scanned")
    if status_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(status_counts.items()))
        print(f"  status breakdown: {summary}")
    if outcome_counts:
        summary = ", ".join(f"{k}={v}" for k, v in sorted(outcome_counts.items()))
        print(f"  case outcomes: {summary}")
    if warnings:
        print(f"  warnings ({len(warnings)}):")
        for w in warnings:
            print(f"    [WARN] {w}")
    if errors:
        print(f"  errors ({len(errors)}):")
        for e in errors:
            print(f"    [ERR]  {e}")
        return 1

    print("  status: OK (0 errors)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
