"""Produce a *corrected copy* of the submitted paper (never touch the original).

Applies only the unambiguous fixes from the audit (docs/05):

  F1  delete the peer-review form table left at the end of the document
  F2  conclusion: "on every metric" -> claim that matches Table 1
  F3  "lnizhearned" -> "learned"
  F4  restore the two lost em dashes ("improvement—validation", "epochs—and")
  F5  restore sentence spacing after punctuation
  F6  citations: NRRT* [6] -> [4]; Dice loss [10] -> [8]
  F7  C_free = C ∪ C_obs  ->  C_free = C ∖ C_obs
  F8  formula (5): "cilp" -> "clip"
  F9  move Table 2 (caption + table) in front of the "4 Discussion" heading
  F10 §2.2: delete the duplicated tail sentence block

Deliberately NOT changed (needs the author's data): the 2016-samples arithmetic,
the seed/RNG protocol behind the 94% success rate, the abstract's 17.4% framing.

Usage:
    python make_revision.py [--src PATH] [--out DIR]
"""

from __future__ import annotations

import argparse
import os
import shutil
import sys

from docx import Document
from docx.oxml.ns import qn

DEFAULT_SRC = (r"C:\Users\kohl\Documents\xwechat_files\wxid_29tmxul0cc5j12_0d56"
               r"\msg\file\2026-11\PHLCSLJN-201012B-G2-终稿.docx")
HERE = os.path.dirname(os.path.abspath(__file__))

W = "{http://schemas.openxmlformats.org/wordprocessingml/2006/main}"
M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
XML_SPACE = "{http://www.w3.org/XML/1998/namespace}space"

log: list[str] = []


def note(msg: str) -> None:
    log.append(msg)
    print(msg)


# ----------------------------------------------------------------------
# low-level text surgery that keeps runs, formatting and equations intact
# ----------------------------------------------------------------------

def _inside_math(node) -> bool:
    anc = node.getparent()
    while anc is not None:
        if isinstance(anc.tag, str) and anc.tag.startswith(M):
            return True
        anc = anc.getparent()
    return False


def _text_nodes(p_el):
    """All w:t under the paragraph that are NOT inside an equation."""
    return [t for t in p_el.iter(qn("w:t")) if not _inside_math(t)]


def _set(node, value: str) -> None:
    node.text = value
    if value != value.strip():
        node.set(XML_SPACE, "preserve")


def replace_in_paragraph(p_el, old: str, new: str) -> bool:
    """Replace *old* by *new* even when it spans several runs."""
    nodes = _text_nodes(p_el)
    if not nodes:
        return False
    texts = [n.text or "" for n in nodes]
    joined = "".join(texts)
    idx = joined.find(old)
    if idx < 0:
        return False

    # map the match onto (node, offset) pairs
    starts, acc = [], 0
    for t in texts:
        starts.append(acc)
        acc += len(t)
    pos = [i for i, t in enumerate(texts) if starts[i] <= idx < starts[i] + len(t)]
    if not pos:
        return False
    first = pos[0]
    end = idx + len(old)
    last = max(i for i, t in enumerate(texts) if starts[i] < end)

    head = texts[first][: idx - starts[first]]
    tail = texts[last][end - starts[last]:]
    _set(nodes[first], head + new + tail)
    for k in range(first + 1, last + 1):
        _set(nodes[k], "")
    return True


def delete_tail(p_el, marker: str) -> bool:
    """Delete everything from *marker* to the end of the paragraph."""
    nodes = _text_nodes(p_el)
    joined = "".join(n.text or "" for n in nodes)
    idx = joined.find(marker)
    if idx < 0:
        return False
    starts, acc = [], 0
    for n in nodes:
        starts.append(acc)
        acc += len(n.text or "")
    for i, n in enumerate(nodes):
        start = starts[i]
        if start + len(n.text or "") <= idx:
            continue
        cut = max(0, idx - start)
        _set(n, (n.text or "")[:cut])
    return True


def find_paragraph(doc, needle: str, startswith: bool = False):
    for p in doc.paragraphs:
        t = p.text.strip()
        if (t.startswith(needle) if startswith else needle in t):
            return p
    return None


# ----------------------------------------------------------------------
# the edits
# ----------------------------------------------------------------------

REPLACEMENTS = [
    # (old, new, expected occurrences, human label)
    ("matches or exceeds Informed RRT* on every metric",
     "matches or exceeds Informed RRT* on path cost and success rate, and "
     "cuts iterations to first solution by 22–28%, at a modest increase in "
     "wall-clock time", 1, "F2 conclusion overclaim"),
    ("lnizhearned", "learned", 1, "F3 typo"),
    ("improvementvalidation", "improvement—validation", 1, "F4 lost em dash"),
    ("epochsand", "epochs—and", 1, "F4 lost em dash"),
    ("RRT*[6],which", "RRT* [6], which", 1, "F5 spacing"),
    ("needed.To", "needed. To", 1, "F5 spacing"),
    ("paths.The final", "paths. The final", 1, "F5 spacing"),
    ("samples.With this data,the", "samples. With this data, the", 1, "F5 spacing"),
    ("along the path,σ=3.0", "along the path, σ=3.0", 1, "F5 spacing"),
    ("Inspired by the learned sampling distribution in NRRT* [6]",
     "Inspired by the learned sampling distribution in NRRT* [4]",
     1, "F6 citation NRRT* -> [4]"),
    ("Unlike NRRT* [6], which relies on A* optimal paths",
     "Unlike NRRT* [4], which relies on A* optimal paths",
     1, "F6 citation NRRT* -> [4]"),
    ("the loss function combines the Dice loss [10]",
     "the loss function combines the Dice loss [8]",
     1, "F6 citation Dice -> [8]"),
    ("gradient signals coming from positive and negative samples [10]",
     "gradient signals coming from positive and negative samples [8]",
     1, "F6 citation Dice weighting -> [8]"),
]


def apply_text_replacements(doc) -> None:
    for old, new, expected, label in REPLACEMENTS:
        hits = 0
        for p in doc.paragraphs:
            while replace_in_paragraph(p._p, old, new):
                hits += 1
        status = "ok" if hits == expected else f"WARN (applied {hits}x)"
        note(f"  [{label}] {status}: {old[:60]!r}")


def fix_math(doc) -> None:
    """F7 / F8: character-level fixes inside equation text nodes."""
    n_union = n_cilp = 0
    for t in doc.element.body.iter(M + "t"):
        if t.text and "\u222a" in t.text:
            t.text = t.text.replace("\u222a", "\u2216")
            n_union += 1
        if t.text and "cilp" in t.text:
            t.text = t.text.replace("cilp", "clip")
            n_cilp += 1
    note(f"  [F7] C_free set operator: {n_union} equation node(s) rewritten "
         f"(U+222A -> U+2216)")
    note(f"  [F8] 'cilp' -> 'clip': {n_cilp} equation node(s)")


def drop_review_form(doc) -> None:
    """F1: remove the peer-review form table appended after the references."""
    tables = doc.tables
    if not tables:
        note("  [F1] no table found, skipped")
        return
    last = tables[-1]
    text = " ".join(c.text for r in last.rows for c in r.cells)
    if "weak areas" in text or "minor revisions" in text:
        el = last._tbl
        el.getparent().remove(el)
        note(f"  [F1] removed trailing peer-review table "
             f"({len(last.rows)} rows, {len(text)} chars)")
    else:
        note("  [F1] last table is not the review form, left untouched")


def move_table2(doc) -> None:
    """F9: put the Table 2 caption + table before the '4 Discussion' heading."""
    cap = find_paragraph(doc, "Table 2.", startswith=True)
    head = find_paragraph(doc, "4 Discussion", startswith=True)
    if cap is None or head is None:
        note("  [F9] caption or heading not found, skipped")
        return
    tbl = cap._p.getnext()
    while tbl is not None and tbl.tag != qn("w:tbl"):
        tbl = tbl.getnext()
    if tbl is None:
        note("  [F9] table body not found, skipped")
        return
    head._p.addprevious(cap._p)
    head._p.addprevious(tbl)
    note("  [F9] moved 'Table 2' caption + table in front of '4 Discussion'")


def dedupe_section_22(doc) -> None:
    """F10: cut the duplicated tail of the paragraph after eq. (5)."""
    for p in doc.paragraphs:
        if "In this formula, K=40" in p.text:
            if delete_tail(p._p, "It is worth noting that, unlike NRRT*"):
                note("  [F10] removed duplicated tail of the eq.(5) paragraph")
                return
    note("  [F10] target paragraph not found, skipped")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--src", default=DEFAULT_SRC)
    ap.add_argument("--out", default=os.path.join(HERE, "revised"))
    args = ap.parse_args()

    if not os.path.isfile(args.src):
        print(f"source not found: {args.src}")
        return 2
    os.makedirs(args.out, exist_ok=True)
    base = os.path.basename(args.src)
    stem, ext = os.path.splitext(base)
    dst = os.path.join(args.out, f"{stem}-修订副件{ext}")

    doc = Document(args.src)
    note(f"opened {base}  ({len(doc.paragraphs)} paragraphs, "
         f"{len(doc.tables)} tables)")

    apply_text_replacements(doc)
    fix_math(doc)
    dedupe_section_22(doc)
    move_table2(doc)
    drop_review_form(doc)

    doc.save(dst)
    note(f"\nsaved -> {dst}  ({os.path.getsize(dst)/1e6:.2f} MB)")

    with open(os.path.join(args.out, "changelog.txt"), "w",
              encoding="utf-8") as f:
        f.write("\n".join(log) + "\n")
    return 0


if __name__ == "__main__":
    sys.exit(main())
