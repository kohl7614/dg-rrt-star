"""Verify the revised copy actually contains the fixes and lost nothing."""

import os
import zipfile

from docx import Document
from docx.oxml.ns import qn

HERE = os.path.dirname(os.path.abspath(__file__))
ORIG = (r"C:\Users\kohl\Documents\xwechat_files\wxid_29tmxul0cc5j12_0d56"
        r"\msg\file\2026-11\PHLCSLJN-201012B-G2-终稿.docx")
REV = os.path.join(HERE, "revised", "PHLCSLJN-201012B-G2-终稿-修订副件.docx")

M = "{http://schemas.openxmlformats.org/officeDocument/2006/math}"
ok = True


def check(cond, msg):
    global ok
    print(("  PASS  " if cond else "  FAIL  ") + msg)
    ok = ok and bool(cond)


def body_text(doc):
    parts = [p.text for p in doc.paragraphs]
    for t in doc.tables:
        for r in t.rows:
            for c in r.cells:
                parts.append(c.text)
    return "\n".join(parts)


def media_stats(path):
    z = zipfile.ZipFile(path)
    media = [n for n in z.namelist() if n.startswith("word/media/")]
    return len(media), sum(z.getinfo(n).file_size for n in media)


def main():
    d = Document(REV)
    txt = body_text(d)

    print("== fixes present ==")
    check("on every metric" not in txt, "conclusion overclaim removed")
    check("cuts iterations to first solution by 22–28%" in txt,
          "replacement claim inserted")
    check("lnizhearned" not in txt and "learned priors" in txt, "typo fixed")
    check("improvement—validation" in txt and "improvementvalidation" not in txt,
          "first em dash restored")
    check("epochs—and" in txt and "epochsand" not in txt, "second em dash restored")
    check("NRRT* [4]" in txt and "NRRT* [6]" not in txt, "NRRT* now cites [4]")
    check("Dice loss [8]" in txt and "Dice loss [10]" not in txt,
          "Dice loss now cites [8]")
    check("RRT*[6],which" not in txt and "RRT* [4], which" in txt,
          "spacing + citation after RRT* (the duplicated sentence it lived in "
          "was removed, so the surviving form is 'RRT* [4], which')")
    check(len(d.tables) == 2, f"review form table removed (tables={len(d.tables)})")
    check("weak areas" not in txt, "reviewer text gone")

    print("== equation fixes ==")
    union = sum((t.text or "").count("\u222a") for t in d.element.body.iter(M + "t"))
    setminus = sum((t.text or "").count("\u2216") for t in d.element.body.iter(M + "t"))
    cilp = sum((t.text or "").count("cilp") for t in d.element.body.iter(M + "t"))
    check(union == 0 and setminus == 1, f"∪ gone, ∖ present (∪={union}, ∖={setminus})")
    check(cilp == 0, "cilp fixed inside the equation")

    print("== section order ==")
    order = [p.text.strip() for p in d.paragraphs if p.text.strip()]
    i_cap = next(i for i, t in enumerate(order) if t.startswith("Table 2."))
    i_head = next(i for i, t in enumerate(order) if t.startswith("4 Discussion"))
    i_31 = next(i for i, t in enumerate(order) if t.startswith("3.2 "))
    check(i_31 < i_cap < i_head, f"Table 2 now before '4 Discussion' "
                                 f"(3.2={i_31}, cap={i_cap}, head={i_head})")

    print("== §2.2 duplication ==")
    check(txt.count("The final dataset contains 3408 training samples") == 1,
          "dataset sentence appears once")
    check(txt.count("relies on A* optimal paths") == 1,
          "A* comparison appears once")

    print("== nothing else lost ==")
    n_o, b_o = media_stats(ORIG)
    n_r, b_r = media_stats(REV)
    check(n_o == n_r and b_o == b_r,
          f"images intact ({n_o} files, {b_o/1e6:.2f} MB -> {n_r}, {b_r/1e6:.2f} MB)")
    check(len(Document(ORIG).paragraphs) == len(d.paragraphs),
          f"paragraph count unchanged ({len(d.paragraphs)})")
    for kw in ("DG-RRT*", "Informed RRT*", "FiLM", "Dice", "AdamW", "105338"):
        check(kw in txt, f"key content still present: {kw}")

    print("\nRESULT:", "ALL CHECKS PASSED" if ok else "SOME CHECKS FAILED")
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
