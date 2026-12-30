#!/usr/bin/env python3
"""Zero-dependency structured query CLI for open-op-wiki.

Returns compact pointer rows (never full file payloads) to avoid Context Rot.

Examples:
  python scripts/query_kb.py --chip 910b --outcome no-gain
  python scripts/query_kb.py --accel npu --bottleneck comm
  python scripts/query_kb.py --chip 5090 --interconnect pcie
  python scripts/query_kb.py --chip arm64 --domain system
  python scripts/query_kb.py --arch moe --chip 910c --json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
MANAGED_DIRS = ("playbooks", "wiki", "cases")
EXCLUDED_FILENAMES = {"index.md", "README.md"}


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


def parse_frontmatter(text: str) -> tuple[dict[str, str], str]:
    lines = text.splitlines()
    if not lines or lines[0].strip() != "---":
        return {}, text
    end_idx = None
    for i in range(1, len(lines)):
        if lines[i].strip() == "---":
            end_idx = i
            break
    if end_idx is None:
        return {}, text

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

    return meta, "\n".join(lines[end_idx + 1 :])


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
            items.append(p.lower())
    return items


def match_tag_field(raw: str, target: str, strict: bool) -> bool:
    vals = parse_list_field(raw)
    t = target.lower()
    if t in vals:
        return True
    if not strict and "any" in vals:
        return True
    return False


def matches_filters(meta: dict[str, str], body: str, args: argparse.Namespace) -> bool:
    if args.domain and meta.get("domain", "").lower() != args.domain.lower():
        return False
    if args.granularity and meta.get("granularity", "").lower() != args.granularity.lower():
        return False
    if args.status and meta.get("status", "").lower() != args.status.lower():
        return False
    if args.outcome and meta.get("outcome", "").lower() != args.outcome.lower():
        return False
    if args.bottleneck:
        b_list = parse_list_field(meta.get("bottleneck", ""))
        if args.bottleneck.lower() not in b_list:
            return False
    if args.arch and not match_tag_field(meta.get("model_arch", ""), args.arch, args.strict_arch):
        return False
    if args.accel and not match_tag_field(meta.get("accelerator", ""), args.accel, args.strict_accel):
        return False
    if args.chip and not match_tag_field(meta.get("chip", ""), args.chip, args.strict_chip):
        return False
    if args.interconnect and not match_tag_field(
        meta.get("interconnect", ""), args.interconnect, args.strict_interconnect
    ):
        return False
    if args.hardware:
        if args.hardware.lower() not in meta.get("hardware", "").lower():
            return False
    if args.stack:
        if args.stack.lower() not in meta.get("stack", "").lower():
            return False
    if args.os_env:
        if args.os_env.lower() not in meta.get("os_env", "").lower():
            return False
    if args.keyword:
        kw = args.keyword.lower()
        haystack = "\n".join(
            [
                meta.get("title", ""),
                meta.get("tags", ""),
                meta.get("workload", ""),
                meta.get("hardware", ""),
                meta.get("os_env", ""),
                body,
            ]
        ).lower()
        if kw not in haystack:
            return False
    if not args.include_deprecated and meta.get("status", "").lower() == "deprecated":
        if not args.status:
            return False
    return True


def main() -> int:
    parser = argparse.ArgumentParser(description="Filter open-op-wiki docs by hardware, architecture, bottleneck, and keywords.")
    parser.add_argument("--domain", help="concepts | inference | data-pipeline | system | hardware")
    parser.add_argument("--granularity", help="L0 | L1 | L2 | L3 | L4 | concept | hardware")
    parser.add_argument(
        "--bottleneck",
        help="compute | memory-bw | cpu-bound | io-bound | comm | memory-cap | launch-bound | numa-remote | os-sched",
    )
    parser.add_argument("--arch", help="Model arch: dense | moe | vlm | diffusion | audio | data-only | any")
    parser.add_argument("--strict-arch", action="store_true", help="Exclude model_arch=any")
    parser.add_argument("--accel", help="Accelerator family: gpu | npu | cpu | any")
    parser.add_argument("--strict-accel", action="store_true", help="Exclude accelerator=any")
    parser.add_argument("--chip", help="Chip/CPU tag: 910b | 910c | 950 | 5090 | h100 | x86 | arm64 | kunpeng")
    parser.add_argument("--strict-chip", action="store_true", help="Exclude chip=any")
    parser.add_argument("--interconnect", help="single-card | pcie | nvlink | hccs | roce | ib | numa | any")
    parser.add_argument("--strict-interconnect", action="store_true", help="Exclude interconnect=any")
    parser.add_argument("--hardware", help="Substring match against hardware detail string")
    parser.add_argument("--stack", help="Substring match against software stack string")
    parser.add_argument("--os-env", help="Substring match against os_env string")
    parser.add_argument("--outcome", help="Case outcome: success | partial | no-gain | failed | reverted")
    parser.add_argument("--status", help="verified | seed | hypothesis | deprecated")
    parser.add_argument("--include-deprecated", action="store_true", help="Include deprecated entries")
    parser.add_argument("-q", "--keyword", help="Case-insensitive keyword search in metadata and body")
    parser.add_argument("--json", action="store_true", help="Output JSON array for programmatic agent use")
    args = parser.parse_args()

    results: list[dict[str, str]] = []
    for folder in MANAGED_DIRS:
        base = ROOT / folder
        if not base.exists():
            continue
        for path in sorted(base.rglob("*.md")):
            if path.name in EXCLUDED_FILENAMES:
                continue
            text = path.read_text(encoding="utf-8")
            meta, body = parse_frontmatter(text)
            if not meta:
                continue
            if matches_filters(meta, body, args):
                results.append(
                    {
                        "path": path.relative_to(ROOT).as_posix(),
                        "granularity": meta.get("granularity", ""),
                        "domain": meta.get("domain", ""),
                        "status": meta.get("status", ""),
                        "outcome": meta.get("outcome", "-"),
                        "accelerator": meta.get("accelerator", "-"),
                        "chip": meta.get("chip", "-"),
                        "interconnect": meta.get("interconnect", "-"),
                        "model_arch": meta.get("model_arch", "-"),
                        "bottleneck": meta.get("bottleneck", "-"),
                        "updated": meta.get("updated", ""),
                        "title": meta.get("title", ""),
                    }
                )

    if args.json:
        print(json.dumps(results, ensure_ascii=False, indent=2))
        return 0

    if not results:
        print("No matching open-op-wiki entries found.")
        return 0

    print(f"Found {len(results)} matching entry(ies):")
    print("| Path | Level | Status | Outcome | Accel / Chip | Arch | Title |")
    print("| :--- | :--- | :--- | :--- | :--- | :--- | :--- |")
    for r in results:
        hw = f"{r['accelerator']} / {r['chip']}"
        print(
            f"| `{r['path']}` | {r['granularity']} | {r['status']} | {r['outcome']} "
            f"| {hw} | {r['model_arch']} | {r['title']} |"
        )
    return 0


if __name__ == "__main__":
    sys.exit(main())
