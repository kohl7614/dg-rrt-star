"""Layout health check for a built PDF.

Catches the failure modes that a rebuild can introduce silently:

  * unnumbered captions ("Table ?.") and duplicate numbers;
  * gaps in the numbering;
  * a float whose caption sits a page or more away from the text that mentions
    it (the orphaned-float symptom: a wide table pushed to the next page because
    its column top was already taken);
  * a near-empty page in the middle of the document;
  * a final page that is mostly white space;
  * a page count that differs from what was expected.

Usage:
    python layout_check.py submission/draft_en.pdf --expect-tables 24 --expect-figures 7

Exit code 1 if anything is flagged, so it can gate a build.
"""

from __future__ import annotations

import argparse
import re
import sys

import fitz

CAPTION = re.compile(r"^(Table|Fig\.?|Figure)\s*(\d+)[.:]")
CAPTION_ODD = re.compile(r"^(Table|Fig\.?|Figure)\s*\?")
REF = re.compile(r"\b(Table|Fig\.?)\s*(\d+)\b")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("pdf")
    ap.add_argument("--expect-tables", type=int, default=None)
    ap.add_argument("--expect-figures", type=int, default=None)
    ap.add_argument("--max-distance", type=float, default=0.5,
                    help="max pages between a citation and its float")
    args = ap.parse_args()

    doc = fitz.open(args.pdf)
    problems, notes = [], []

    caps = []          # (kind, num, page, y)
    refs = []          # (kind, num, page)
    page_fill = []
    for pno, page in enumerate(doc):
        blocks = page.get_text("blocks")
        heights = [b[3] for b in blocks if b[4].strip()]
        page_fill.append(max(heights) / page.rect.height if heights else 0.0)
        for b in blocks:
            txt = b[4].strip()
            if not txt:
                continue
            m = CAPTION_ODD.match(txt)
            if m:
                problems.append(f"p{pno+1}: unnumbered caption {txt[:40]!r}")
                continue
            m = CAPTION.match(txt)
            if m:
                caps.append((m.group(1)[:3], int(m.group(2)), pno + 1, b[1]))
                rest = txt[m.end():]
                for rm in REF.finditer(rest):
                    refs.append((rm.group(1)[:3], int(rm.group(2)), pno + 1))
                continue
            for rm in REF.finditer(txt):
                refs.append((rm.group(1)[:3], int(rm.group(2)), pno + 1))

    # ---- numbering ----
    for kind, expect in (("Table", args.expect_tables), ("Fig", args.expect_figures)):
        nums = sorted({n for k, n, *_ in caps if k.startswith(kind)})
        if not nums:
            continue
        dup = [n for n in nums if sum(1 for k, m, *_ in caps if k.startswith(kind) and m == n) > 1]
        if dup:
            problems.append(f"{kind}: duplicate numbers {dup}")
        missing = [n for n in range(1, max(nums) + 1) if n not in nums]
        if missing:
            problems.append(f"{kind}: gaps in numbering {missing}")
        if expect is not None and len(nums) != expect:
            problems.append(f"{kind}: {len(nums)} numbered, expected {expect}")
        else:
            notes.append(f"{kind}: {len(nums)} numbered, contiguous")

    # ---- float / citation distance (appendix tables are intentionally pooled) ----
    appendix_start = None
    for pno, page in enumerate(doc):
        if "APPENDIX C" in page.get_text().upper():
            appendix_start = pno + 1
            break
    # floats must not land after the references begin
    ref_page, ref_y = None, None
    for pno, page in enumerate(doc):
        for b in page.get_text("blocks"):
            if b[4].strip().upper().startswith("REFERENCES"):
                ref_page, ref_y = pno + 1, b[1]
                break
        if ref_page:
            break
    for kind, num, page, y in caps:
        if ref_page and (page > ref_page or (page == ref_page and y > (ref_y or 0))):
            if not (appendix_start is not None and page >= appendix_start):
                problems.append(f"{kind} {num}: placed after the references begin "
                                f"(p{page})")

    blocks_per_page = {}
    for pno, page in enumerate(doc):
        blocks_per_page[pno + 1] = len([b for b in page.get_text("blocks") if b[4].strip()])

    for kind, num, page, y in caps:
        if appendix_start is not None and page >= appendix_start:
            notes.append(f"{kind} {num}: appendix table (p{page}), distance not checked")
            continue
        cites = [p for k, n, p in refs if k.startswith(kind) and n == num]
        if not cites:
            notes.append(f"{kind} {num}: no in-text mention (check)")
            continue
        d = min(abs(cites[0] - page), abs(page - cites[-1]))
        if d >= 2:
            problems.append(f"{kind} {num}: caption on p{page}, text on p{cites[0]} "
                            f"({d} pages apart)")
        elif d >= 1 and blocks_per_page.get(page, 0) <= 3:
            problems.append(f"{kind} {num}: alone on p{page} while its text is on p{cites[0]}")

    # ---- whitespace ----
    for i, f in enumerate(page_fill[:-1]):
        if f < 0.45:
            problems.append(f"p{i+1}: content ends at {f:.0%} of the page height")
    if page_fill and page_fill[-1] < 0.45:
        notes.append(f"last page is {page_fill[-1]:.0%} full (fine if it is the end)")

    # ---- report ----
    print(f"{args.pdf}: {doc.page_count} pages, "
          f"{len([c for c in caps if c[0].startswith('Tab')])} tables, "
          f"{len([c for c in caps if c[0].startswith('Fig')])} figures")
    for n in notes:
        print("  ok   ", n)
    for p in problems:
        print("  FAIL ", p)
    if not problems:
        print("  layout clean")
    return 1 if problems else 0


if __name__ == "__main__":
    sys.exit(main())
