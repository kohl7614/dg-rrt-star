# 投稿排版：IEEEtran 会议格式

这个目录里是从 `../draft_en.md` **自动生成**的 LaTeX 源与编译好的 PDF。

| 文件 | 说明 |
|---|---|
| `draft_en.tex` | 由 `../../make_latex.py` 生成，**不要手改** |
| `draft_en.pdf` | pdflatex 编译产物（6 页，IEEE 会议双栏）|
| `figures/*.pdf` | 论文用图（由 `../figures/*.png` 对应的 PDF 版本复制而来）|

## 重新生成

```bash
cd evaluation/paper
python make_latex.py                 # md -> submission/draft_en.tex（并复制图）
cd submission
pdflatex draft_en.tex                # 第一次：生成 aux
pdflatex draft_en.tex                # 第二次：交叉引用/页码稳定
```

> 之所以要跑两遍，是因为 `\label`/`\ref` 与参考文献在第二遍才定稿。
> 本目录只应提交 `.tex` 与 `.pdf`；`.aux`、`.log`、`.out` 是编译中间产物。

## 生成器的行为

`make_latex.py` 不是通用 Markdown 转换器，它只处理这份稿子的结构：

| Markdown | LaTeX |
|---|---|
| `## N Title` | `\section{Title}`（数字前缀会剥掉，因为 LaTeX 自己编号）|
| `**4.1 Title.**` | `\subsection{Title}` |
| 管道表格 | `booktabs` 的 `tabular`，宽表自动用 `table*` 跨栏 |
| `![Figure N](path)` + 下一段 `**Figure N — ...**` | `figure` 环境 + `\caption` |
| ```` ```bash ```` 代码块 | `\begin{verbatim}` |
| `[n] 参考文献` | `thebibliography` |
| `**粗体**` / `*斜体*` / `` `代码` `` | `\textbf` / `\emph` / `\texttt` |

三个必须注意的细节：

1. **`RRT\*` 的转义星号要在正则之前保护**，否则会被当成斜体定界符，吞掉后面整段；
2. **参考文献块由下一个标题结束**——本稿的附录在 References 之后，不这么处理会被一起吞掉；
3. **附录用 `\section*`**：IEEEtran 的 `\appendix` 会把节标题吃掉，只剩一个 "APPENDIX"。

## 表格编号

PDF 里内联的 4 张表沿用**主表编号**（10、13、14、15），与正文里的 "(Table 10)" 等引用一致；
完整 15 张表由 `../build_tables.py` 生成在 `../tables.md`。
因此 PDF 中表的编号是跳号的，这是有意的——投稿时若要内联全部 15 张，删掉 `TABLE_CAPTIONS`
里手动编号、改用 LaTeX 自增即可。

## 编译环境

TeX Live 2026（pdflatex + T1 字体编码）。中文不出现在这份 PDF 里；
若以后要加中文，改用 `xelatex` + `ctex`。
