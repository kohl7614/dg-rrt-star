"""Convert evaluation/paper/draft_en.md into an IEEEtran conference LaTeX file.

The draft is written in Markdown with a handful of inline pipe tables and four
figures.  Converting by hand risks transcription errors in exactly the numbers
the paper is about, so this script does it mechanically:

  headings        -> \\section / \\subsection
  **4.1 X.**      -> \\subsection{X}          (the draft's inline sub-headings)
  pipe tables     -> booktabs tabular, numbered with the paper's master numbers
  ![Figure N]     -> figure environment using the PDF figures
  [n] references  -> thebibliography

Exotic characters (— – − × → § ≈ µ σ ±) are mapped to LaTeX equivalents because
pdflatex with T1 fontenc does not carry all of them.

Usage:
    python evaluation/paper/make_latex.py
    cd evaluation/paper/submission && pdflatex draft_en.tex   (twice)
"""

from __future__ import annotations

import os
import re
import shutil

HERE = os.path.dirname(os.path.abspath(__file__))
SRC = os.environ.get("DGRRT_SRC", os.path.join(HERE, "draft_en.md"))
OUTDIR = os.path.join(HERE, "submission")
OUT = os.environ.get("DGRRT_OUT", os.path.join(OUTDIR, "draft_en.tex"))
FIGSRC = os.path.join(HERE, "figures")
FIGDST = os.path.join(OUTDIR, "figures")

# the draft inlines four of the fifteen master tables
TABLE_CAPTIONS = {
    "budget": ("10", "Spending the insurance premium on retries instead of on a prior."),
    "vs baseline": ("13", "Metric dependence: the prior arm against each baseline under four cost definitions."),
    "cost change": ("14", "Pre-registered forward validation on eight fresh scenes."),
    "refinement (s)": ("21", "The decisive control: the strong baseline's own path gets the same refinement."),
    "p (BH)": ("22", "Learned prior versus restarting on identical queries."),
    "seed source": ("25", "Seed source against refinement under an equal wall clock."),
    "discordant": ("20", "Learned prior versus restarting on identical queries."),
    "prior + tube": ("19", "Regime map along a difficulty axis: retries versus a prior."),
    "random round (mean)": ("18", "How many rounds to run: round 1 against a random round and the best round."),
    "checks": ("16", "The strongest asymptotically-optimal baseline: warm-started BIT* versus prior + tube."),
    "first solution (mean)": ("15", "Reproduction of a published learned method: Neural RRT* versus RRT* on the authors' benchmark."),
}

CHARMAP = {
    "—": "---", "–": "--", "−": "$-$", "×": "$\\times$", "→": "$\\rightarrow$",
    "§": "\\S", "≈": "$\\approx$", "µ": "$\\mu$", "±": "$\\pm$",
    "σ": "$\\sigma$", "Δ": "$\\Delta$", "∗": "*",
    "ρ": "$\\rho$", "α": "$\\alpha$", "β": "$\\beta$", "γ": "$\\gamma$",
    "δ": "$\\delta$", "θ": "$\\theta$", "λ": "$\\lambda$", "τ": "$\\tau$",
    "ε": "$\\epsilon$", "π": "$\\pi$",
}


def esc(text: str) -> str:
    """Escape LaTeX specials, but keep $...$ math spans untouched."""
    out, i = [], 0
    for m in re.finditer(r"\$[^$]{1,80}\$", text):
        out.append(_esc_plain(text[i:m.start()]))
        out.append(m.group(0))
        i = m.end()
    out.append(_esc_plain(text[i:]))
    return "".join(out)


def _esc_plain(s: str) -> str:
    s = s.replace("\\*", "\x00")           # RRT\* -> placeholder
    for k, v in CHARMAP.items():
        s = s.replace(k, v)
    s = s.replace("&", "\\&").replace("%", "\\%").replace("#", "\\#")
    s = s.replace("_", "\\_")
    s = s.replace("~", "\\textasciitilde{}").replace("^", "\\textasciicircum{}")
    s = s.replace("\x00", "*")
    return s


def inline(text: str) -> str:
    """Handle **bold**, *italic*, `code` and the escaped asterisk.

    ``\*`` (the literal asterisk in "RRT*") must be protected *before* the
    italic regex runs, otherwise every occurrence turns into an unmatched
    emphasis delimiter that swallows the following paragraph.
    """
    text = text.replace("\\*", "\x00")
    text = re.sub(r"\*\*(.+?)\*\*", lambda m: "\x01" + m.group(1) + "\x02", text)
    text = re.sub(r"(?<!\*)\*(?!\*)([^*\n]+?)(?<!\*)\*(?!\*)",
                  lambda m: "\x03" + m.group(1) + "\x04", text)
    text = re.sub(r"`([^`]+)`", lambda m: "\x05" + m.group(1) + "\x06", text)
    text = esc(text)
    text = text.replace("\x00", "*")
    text = text.replace("\x01", "\\textbf{").replace("\x02", "}")
    text = text.replace("\x03", "\\emph{").replace("\x04", "}")
    text = text.replace("\x05", "\\texttt{").replace("\x06", "}")
    return text


def parse_table(lines, start):
    """Return (rows, next_index) for a pipe table starting at lines[start]."""
    rows = []
    i = start
    while i < len(lines) and lines[i].lstrip().startswith("|"):
        raw = lines[i].strip()
        cells = [c.strip() for c in raw.strip("|").split("|")]
        rows.append(cells)
        i += 1
    if len(rows) >= 2 and re.match(r"^[-: ]+$", rows[1][0]):
        rows.pop(1)
    return rows, i


def table_latex(rows, num=None, caption=None, as_float=True):
    header = rows[0]
    body = rows[1:]
    ncol = len(header)
    if num is None:
        key = None
        # longest key first: "discordant" must win over the generic "budget"
        for k in sorted(TABLE_CAPTIONS, key=len, reverse=True):
            if any(k.lower() in h.lower() for h in header):
                key = k
                break
        num, caption = TABLE_CAPTIONS.get(key, ("?", "Results."))

    # a standalone cut may renumber tables (workshop version: 21->1, 20->2)
    _rn = os.environ.get("DGRRT_RENUMBER", "")
    if _rn:
        for pair in _rn.split(","):
            a, b = pair.split(":")
            if str(num) == a.strip():
                num = b.strip()
    caption = inline(caption) if caption else caption
    spec = "l" + "r" * (ncol - 1)
    wide = ncol >= 6 and as_float
    env = "table*" if wide else "table"
    if as_float:
        out = [f"\\begin{{{env}}}[t]", "\\centering", "\\footnotesize",
               f"\\caption{{Table {num}. {caption}}}",
               f"\\label{{tab:{num}}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
               " & ".join(inline(c) for c in header) + " \\\\", "\\midrule"]
    else:
        out = ["\\begin{table}[H]", "\\centering", "\\footnotesize",
               f"\\caption{{Table {num}. {caption}}}",
               f"\\label{{tab:{num}}}", f"\\begin{{tabular}}{{{spec}}}", "\\toprule",
               " & ".join(inline(c) for c in header) + " \\\\", "\\midrule"]
    for r in body:
        r = r + [""] * (ncol - len(r))
        out.append(" & ".join(inline(c) for c in r[:ncol]) + " \\\\")
    if as_float:
        out += ["\\bottomrule", "\\end{tabular}", f"\\end{{{env}}}"]
    else:
        out += ["\\bottomrule", "\\end{tabular}", "\\end{table}", "\\vspace{1mm}"]
    return "\n".join(out)



def parse_tables_en(text):
    """Split tables_en.md into [{num, caption, rows}] blocks."""
    import re as _re
    blocks, cur = [], None
    for ln in text.split("\n"):
        m = _re.match(r"^## Table (\d+)\.\s*(.*)$", ln)
        if m:
            cur = {"num": int(m.group(1)), "caption": m.group(2).strip(), "rows": []}
            blocks.append(cur)
            continue
        if cur is None:
            continue
        if ln.startswith("|"):
            cur["rows"].append([c.strip() for c in ln.strip().strip("|").split("|")])
        elif ln.startswith("source:"):
            continue
    out = []
    for b in blocks:
        rows = b["rows"]
        if len(rows) >= 2 and re.match(r"^[-: ]+$", rows[1][0] if rows[1] else ""):
            rows = [rows[0]] + rows[2:]
        if len(rows) >= 2:
            b["rows"] = rows
            out.append(b)
    return out


def main():
    md = open(SRC, encoding="utf-8").read().replace("\r\n", "\n")
    lines = md.split("\n")

    # ---------------------------------------------------------- front matter
    title = ""
    subtitle = ""
    for ln in lines:
        if ln.startswith("# ") and not title:
            title = ln[2:].strip()
        elif ln.startswith("## ") and title and not subtitle:
            subtitle = ln[3:].strip()
            break

    m = re.search(r"\*\*Keywords\*\*:\s*(.+)", md)
    keywords = inline(m.group(1).strip()) if m else ""

    # abstract = text between '### Abstract' and '**Keywords**'
    a0 = md.find("### Abstract")
    a1 = md.find("**Keywords**")
    abstract_md = md[a0 + len("### Abstract"):a1].strip() if 0 <= a0 < a1 else ""
    abstract_md = "\n\n".join(p for p in abstract_md.split("\n\n")
                              if not p.startswith("!["))
    abstract = inline(abstract_md.replace("\n", " ")).strip()

    # ---------------------------------------------------------------- body
    body = []
    buf = []

    def flush():
        if buf:
            body.append(inline(" ".join(x.strip() for x in buf)))
            buf.clear()

    i = 0
    in_refs = False
    in_abstract = False
    in_frontmatter = False
    appendix_started = False
    refs = []
    while i < len(lines):
        ln = lines[i]

        if ln.startswith("## References"):
            flush()
            in_refs = True
            i += 1
            continue
        if in_refs:
            m2 = re.match(r"^\[(\d+)\]\s*(.+)$", ln.strip())
            if m2:
                refs.append((m2.group(1), inline(m2.group(2))))
                i += 1
                continue
            if not ln.strip():
                i += 1                      # blank line inside the block
                continue
            if not ln.startswith("#"):
                i += 1                      # stray line inside the block
                continue
            in_refs = False                 # a heading ends the references

        if ln.startswith("### Abstract"):
            flush()
            in_abstract = True
            i += 1
            continue
        if in_abstract:
            if ln.startswith("**Keywords**"):
                in_abstract = False
            i += 1
            continue
        if ln.startswith("*Draft v0.1"):
            flush()
            i += 1
            continue
        if not ln.strip() or ln.strip() == "---":
            if ln.strip() == "---":
                in_frontmatter = False      # a horizontal rule ends the cover
            flush()
            i += 1
            continue
        if ln.startswith("# "):
            flush()
            i += 1
            continue
        if subtitle and ln.strip() == "## " + subtitle:
            flush()
            in_frontmatter = True
            i += 1
            continue
        if in_frontmatter:
            if ln.startswith("---") or ln.startswith("#"):
                in_frontmatter = False      # front matter ends here
            else:
                i += 1                      # authors, draft note, etc.
                continue
        if ln.startswith("## "):
            flush()
            t = ln[3:].strip()
            if t.lower().startswith("appendix"):
                # IEEEtran's \appendix swallows the section title, so keep these
                # unnumbered and type the full heading instead.
                body.append("\\section*{%s}" % inline(t))
            else:
                t = re.sub(r"^\d+(\.\d+)?\.?\s+", "", t)   # "4 Results" -> "Results"
                body.append("\\section{%s}" % inline(t))
            i += 1
            continue
        if ln.startswith("### "):
            flush()
            body.append("\\subsection{%s}" % inline(ln[4:].strip()))
            i += 1
            continue

        # inline bold sub-heading: "**4.1 X (Table 1).** rest..."
        m3 = re.match(r"^\*\*(\d+\.\d+)\s+(.+?)\*\*\s*(.*)$", ln)
        if m3:
            flush()
            body.append("\\subsection{%s}" % inline(m3.group(2).rstrip(".")))
            if m3.group(3).strip():
                buf.append(m3.group(3).strip())
            i += 1
            continue

        # figure: ![Figure N](path) followed by a (possibly wrapped) caption
        m4 = re.match(r"^!\[.*?\]\((.+?)\)\s*$", ln)
        if m4:
            flush()
            path = m4.group(1)
            j = i + 1
            while j < len(lines) and not lines[j].strip():
                j += 1
            cap_lines = []
            while j < len(lines) and lines[j].strip():
                cap_lines.append(lines[j].strip())
                if re.search(r"\*\*\s*$", lines[j].strip()):
                    j += 1
                    break
                j += 1
            cap = " ".join(cap_lines)
            mc = re.match(r"^\*\*Figure\s*(\d+)\s*[—-]\s*(.+?)\*\*(.*)$", cap)
            if mc:
                cap_tex = inline(mc.group(2))
                rest = mc.group(3).strip()
                if rest:
                    cap_tex += ". " + inline(rest)
            else:
                cap_tex = inline(cap)
            i = j
            fname = os.path.basename(path).replace(".png", ".pdf")
            tag = fname.split("_")[0]
            body.append("\\begin{figure}[t]\n\\centering\n"
                        "\\includegraphics[width=\\linewidth]{{figures/%s}}\n"
                        "\\caption{%s}\n\\label{fig:%s}\n"
                        "\\end{figure}" % (fname, cap_tex, tag))
            continue

        if ln.startswith("```"):
            flush()
            i += 1
            code = []
            while i < len(lines) and not lines[i].startswith("```"):
                code.append(lines[i].rstrip())
                i += 1
            i += 1                          # skip the closing fence
            body.append("{\\small\n\\begin{verbatim}\n" + "\n".join(code) +
                        "\n\\end{verbatim}\n}")
            continue

        if ln.lstrip().startswith("|"):
            flush()
            rows, ni = parse_table(lines, i)
            if len(rows) >= 2:
                body.append(table_latex(rows))
            i = ni
            continue

        buf.append(ln)
        i += 1
    flush()

    # ---- Appendix C: every table the main text does not inline -----------
    if os.environ.get("DGRRT_APPENDIX", "1") == "0":
        inline_nums = set(range(1, 100))
    else:
        # 22 has a caption key for the workshop cut but is not inlined here
        inline_nums = ({int(v[0]) for v in TABLE_CAPTIONS.values()} | {16, 18}) - {22}
    ten = os.path.join(HERE, "tables_en.md")
    if os.path.exists(ten):
        blocks = parse_tables_en(open(ten, encoding="utf-8").read())
        extra = [b for b in blocks if b["num"] not in inline_nums]
        if extra:
            body_tex = "\n\n".join(body)
            extra_tex = ["\n\n\\section*{Appendix C: Full result tables}"]
            extra_tex.append("\\noindent\\emph{Every table in the study; tables "
                             "already inlined in the results section are not repeated. "
                             "Numbers are recomputed from the per-run records.}")
            for b in extra:
                extra_tex.append(table_latex(b["rows"], num=b["num"],
                                             caption=b["caption"], as_float=False))
            body_tex += "\n\n".join(extra_tex)
            body = [body_tex]

    # ------------------------------------------------------------ assemble
    tex = r"""\documentclass[conference]{IEEEtran}
\usepackage[utf8]{inputenc}
\usepackage[T1]{fontenc}
\usepackage{textcomp}
\usepackage{amsmath,amssymb}
\usepackage{graphicx}
\usepackage{booktabs}
\usepackage{caption}
\usepackage{float}
\captionsetup[table]{labelformat=empty}
\usepackage{array}
\usepackage{url}
\usepackage[hidelinks]{hyperref}
\graphicspath{{figures/}}

\title{%s \\[6pt] \large %s}
\author{\IEEEauthorblockN{Yuxiang Yang}\\
\IEEEauthorblockA{{Guangdong University of Finance and Economics}\\ {xiaoda614@qq.com}\\ {\url{https://github.com/kohl7614}}}}
\begin{document}
\maketitle
\begin{abstract}
%s
\end{abstract}
\begin{IEEEkeywords}
%s
\end{IEEEkeywords}

%s

""" % (inline(title), inline(subtitle), abstract, keywords, "\n\n".join(body))

    if refs:
        tex += "\n\\begin{thebibliography}{99}\n"
        for num, txt in refs:
            tex += f"\\bibitem{{ref{num}}} {txt}\n\n"
        tex += "\\end{thebibliography}\n"

    tex += "\n\\end{document}\n"

    os.makedirs(OUTDIR, exist_ok=True)
    os.makedirs(FIGDST, exist_ok=True)
    for f in os.listdir(FIGSRC):
        if f.endswith(".pdf"):
            shutil.copy2(os.path.join(FIGSRC, f), os.path.join(FIGDST, f))
    # the appendix tables are wider than a column: full page
    tex = tex.replace("\\section*{Appendix C:", "\\onecolumn\n\\section*{Appendix C:")

    with open(OUT, "w", encoding="utf-8") as fh:
        fh.write(tex)
    print(f"wrote {OUT}")
    print(f"figures copied: {len(os.listdir(FIGDST))}")
    print(f"tables: {tex.count(chr(92) + 'begin{table')}  figures: {tex.count(chr(92) + 'begin{figure}')}"
          f"  refs: {len(refs)}")


if __name__ == "__main__":
    main()
