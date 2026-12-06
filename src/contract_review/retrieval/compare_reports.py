"""compare_reports.py - put two reports of the same draft side by side.

    python -m contract_review.retrieval.compare_reports reports\\a.xlsx reports\\b.json

Each report may be the JSON report or the Excel workbook made from it. Use it to judge a
change - another model, other instructions, new knowledge-base documents:
  - how many parts each report calls consistent / deviates / not covered (the AI verdict)
  - how many parts each puts on each sheet
  - every part where the AI verdict or the AI suggestion differs, with both explanations
  - the AI usage of each (JSON only; a workbook does not hold it)

Only reads the two files; nothing is sent anywhere. The result is printed and saved next to the
second report as <second report>_vs_<first report>.txt.
"""
from __future__ import annotations

import argparse
import json
import sys
import textwrap
from collections import Counter
from dataclasses import dataclass, field
from pathlib import Path

__all__ = ["Part", "Report", "compare", "main", "read_report"]

WIDTH = 100
VERDICTS = ["Consistent", "Deviates", "Not covered", "Could not be checked", "Not available"]


@dataclass
class Part:
    clause: str
    draft_text: str
    sheet: str
    verdict: str          # the AI verdict label, "" without AI
    explanation: str
    suggestion: str       # "Knowledge base" / "Draft contract", "" without a suggestion


@dataclass
class Report:
    path: Path
    usage: str = ""
    parts: dict[tuple[str, str], Part] = field(default_factory=dict)


def read_report(path: str | Path) -> Report:
    """Every draft part of a JSON report or an Excel workbook made from one."""
    path = Path(path)
    if path.suffix.lower() == ".json":
        return _read_json(path)
    if path.suffix.lower() == ".xlsx":
        return _read_xlsx(path)
    raise ValueError(f"{path.name}: give a report .json or .xlsx file")


def _key(clause: str, text: str) -> tuple[str, str]:
    return clause, " ".join(str(text).split())[:120]


def _read_json(path: Path) -> Report:
    doc = json.loads(path.read_text(encoding="utf-8"))
    if "sheets" not in doc:
        raise ValueError(f"{path.name}: not a report document (no sheets)")
    labels = {c["value"]: c["label"] for c in doc.get("choices", {}).get("use", [])}
    ai = doc.get("ai") or {}
    usage = ""
    if ai:
        cost = ai.get("estimated_cost_usd")
        usage = (f"{ai.get('comparison_model')}, {ai.get('calls')} call(s), "
                 f"{ai.get('input_tokens'):,} input / {ai.get('output_tokens'):,} output tokens"
                 + (f", about ${cost:.2f}" if cost is not None else ""))
    report = Report(path, usage)
    for sheet in doc["sheets"]:
        for row in sheet["rows"]:
            a, s = row.get("ai") or {}, row.get("ai_suggestion") or {}
            report.parts[_key(row["clause"], row["draft_text"])] = Part(
                row["clause"], row["draft_text"], sheet["name"], a.get("verdict_label", ""),
                a.get("explanation", ""), labels.get(s.get("use"), s.get("use", "") or ""))
    return report


def _read_xlsx(path: Path) -> Report:
    from openpyxl import load_workbook
    wb = load_workbook(path, read_only=True)
    report = Report(path)
    for ws in wb.worksheets:
        rows = list(ws.iter_rows(min_row=4, values_only=True))
        if not rows or "Draft text" not in rows[0]:
            continue
        header = list(rows[0])
        for values in rows[1:]:
            row = dict(zip(header, values, strict=False))
            if not row.get("Draft text"):
                continue
            report.parts[_key(row.get("Clause") or "", row["Draft text"])] = Part(
                row.get("Clause") or "", row["Draft text"], ws.title,
                row.get("AI verdict") or "", row.get("AI explanation") or "",
                row.get("AI suggests: use") or "")
    if not report.parts:
        raise ValueError(f"{path.name}: no draft parts found - is this a review workbook?")
    return report


def _wrap(text: str, indent: str = "", sub: str | None = None) -> list[str]:
    return textwrap.wrap(" ".join(str(text).split()), WIDTH, initial_indent=indent,
                         subsequent_indent=indent if sub is None else sub) or [indent]


def compare(a: Report, b: Report) -> str:
    """The comparison as text: totals, agreement, every disagreement."""
    out = ["=" * WIDTH, "COMPARISON OF TWO REPORTS", "=" * WIDTH,
           f"A: {a.path.name}", f"B: {b.path.name}", ""]
    out += [f"{'':28}{'A':>10}{'B':>10}", "-" * 48,
            f"{'draft parts':28}{len(a.parts):>10}{len(b.parts):>10}"]
    va = Counter(p.verdict for p in a.parts.values())
    vb = Counter(p.verdict for p in b.parts.values())
    for v in VERDICTS:
        if va[v] or vb[v]:
            out.append(f"{'AI: ' + v.lower():28}{va[v]:>10}{vb[v]:>10}")
    sa = Counter(p.sheet for p in a.parts.values())
    sb = Counter(p.sheet for p in b.parts.values())
    for sheet in dict.fromkeys([*sa, *sb]):
        out.append(f"{'sheet: ' + sheet:28}{sa[sheet]:>10}{sb[sheet]:>10}")
    for label, r in (("A", a), ("B", b)):
        out += _wrap(f"{label} cost: {r.usage or 'not in this file'}")

    both = [k for k in dict.fromkeys([*a.parts, *b.parts]) if k in a.parts and k in b.parts]
    differ = [k for k in both if (a.parts[k].verdict, a.parts[k].suggestion, a.parts[k].sheet)
              != (b.parts[k].verdict, b.parts[k].suggestion, b.parts[k].sheet)]
    only = len(set(a.parts) ^ set(b.parts))
    same = sum(a.parts[k].verdict == b.parts[k].verdict for k in both)
    out += ["", f"Same AI verdict: {same} of {len(both)} parts in both reports "
                f"({same / (len(both) or 1):.0%})."]
    if only:
        out += _wrap(f"{only} part(s) appear in only one report; they are left out.")
    out += ["", "WHERE THE REPORTS DIFFER", "-" * WIDTH]
    if not differ:
        out.append("  None.")
    for k in differ:
        pa, pb = a.parts[k], b.parts[k]
        out += ["", pa.clause, *_wrap(f'"{pa.draft_text[:80]}…"', "  ")]
        for label, p in (("A", pa), ("B", pb)):
            line = f"{label}: [{p.sheet}] {p.verdict or 'no AI verdict'}"
            if p.suggestion:
                line += f"; suggests {p.suggestion}"
            out += _wrap(f"{line}. {p.explanation}", "    ", "       ")
    return "\n".join(out) + "\n"


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m contract_review.retrieval.compare_reports",
                                     description="Compare two reports of the same draft.")
    parser.add_argument("first", type=Path, help="report A (.json or .xlsx)")
    parser.add_argument("second", type=Path, help="report B (.json or .xlsx)")
    args = parser.parse_args(argv)
    for p in (args.first, args.second):
        if not p.is_file():
            parser.error(f"report not found: {p}")
    try:
        text = compare(read_report(args.first), read_report(args.second))
    except (ValueError, json.JSONDecodeError) as exc:
        print(f"Cannot compare: {exc}", file=sys.stderr)
        return 1
    out = args.second.with_name(f"{args.second.stem}_vs_{args.first.stem}.txt")
    out.write_text(text, encoding="utf-8")
    try:
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    except (AttributeError, ValueError):
        pass
    print(text)
    print(f"Saved: {out.resolve()}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
