# 投稿包：workshop 版

> 稿件：`submission/draft_workshop.pdf`（**4 页**，3 表 1 图 15 文献）
> 这就是提交文件本身，不再另存副本——副本会过期，已经踩过一次。
> 完整版：`submission/draft_en.pdf`（14 页，24 表 7 图），用于期刊或扩展版

---

## 一、可投的 venue（2026-12-05 核对）

| 目标 | 状态 | 论文截止 | 备注 |
|---|---|---|---|
| **ICRA 2027 workshop**（首尔，5/24–28）| workshop 提案已截止（9/1 预提案、11/1 全提案）| **名单 2027-01-31 公布**，各 workshop 论文截止通常 **2–4 月** | 主目标：这篇的形态正中 workshop |
| **RSS 2027 workshop**（雅典，7/6–11）| 提案 **2026-12-20** 截止 | 论文通常 **4–5 月** | 备选；提案阶段与我们无关，等 workshop 名单 |
| IROS 2027 workshop | 时间未公布 | 预计 6–7 月 | 第三备选 |
| IEEE Access / Frontiers | 滚动投稿 | 随时 | 期刊路线，需要 APC |
| **TechRxiv 预印本** | 随时 | 即时 | 立刻拿到 DOI，可写进 CV |

来源：[ICRA 2027 征稿](https://2027.ieee-icra.org/contribute/call-for-workshop-and-tutorial/)、
[RSS 2027](https://roboticsconference.org/)、[ICRA 2027 日期](https://www.ieee-ras.org/conferences-workshops/fully-sponsored/icra/)

### 我的建议

1. **本周**：挂 TechRxiv 预印本（无需背书，给 DOI）。
2. **2027-01-31 之后**：ICRA 2027 的 workshop 名单公布，挑 1–2 个"评测 / 学习规划 / 可复现性"主题的，
   按它们的页数限制微调后投出。
3. **同期**：RSS 2027 workshop 作为备选。

## 二、页数与格式核对

| 项 | 要求（常见）| 本稿 | 结论 |
|---|---|---|---|
| 页数 | 短篇类多为 2–4 页；长篇类要求 4–8 页 | **4 页**（含文献）| ✅ 两类都合规 |
| 双栏 IEEEtran | 是 | 是（conference 模式）| ✅ |
| 匿名 | workshop 一般不要求 | 署名 | ✅ 若要求匿名需去掉作者块 |
| 表号连续 | 是 | 1、2 | ✅ 已重编 |

⚠️ 具体 workshop 可能要求"4 页正文 + 无限参考文献"或"3 页"。
拿到 CFP 后如需压缩，先砍 §2 Related Work 的第二段和 §5 的方法论两段。

## 三、投稿要素

**Title**
What Does a Learned Prior Actually Buy? An Empirical Decomposition of
Learning-Guided Sampling-Based Planning

**Authors**
Yuxiang Yang, Guangdong University of Finance and Economics
xiaoda614@qq.com · https://github.com/kohl7614

**Abstract**（与 PDF 一致，约 170 词）
见 `draft_workshop.md` 的 Abstract 段。

**Keywords**
sampling-based planning; RRT*; learning-guided sampling; empirical evaluation;
reproducibility

**Code / data**
https://github.com/kohl7614/dg-rrt-star

## 四、Cover letter（可改）

> Dear Workshop Organizers,
>
> We would like to submit "What Does a Learned Prior Actually Buy? An Empirical
> Decomposition of Learning-Guided Sampling-Based Planning" for consideration at
> [WORKSHOP NAME].
>
> The paper asks a question that the learning-guided planning literature reports
> but rarely isolates: how much of a reported speed-up is due to the prior, and
> how much is due to the refinement and the extra compute that always accompany
> it. By injecting priors exogenously into an unmodified RRT*, we can hold those
> other components fixed. The central result is that the gain usually credited to
> the prior belongs to the refinement: giving a strong classical baseline's own
> path the same refinement beats the prior pipeline outright (5.67 against 6.01
> rad, p < 0.0001), with no prior at all.
>
> We believe this fits [WORKSHOP NAME] because it is an evaluation contribution
> rather than a new planner, because it reports its own retractions (two of our
> earlier claims did not survive a control), and because every number in the paper
> is regenerated from per-run records by script.
>
> The work is a solo undergraduate project with no external funding and no
> conflicts of interest. Code, data and all result records are public.
>
> Sincerely,
> Yuxiang Yang

## 五、提交前的检查清单

- [ ] 页数符合目标 workshop 的 CFP（当前 4 页含文献）
- [ ] 作者块与邮箱正确
- [ ] 仓库 URL 可访问
- [ ] 若要求匿名：删除作者块与 GitHub 链接
- [ ] 若要求 copyright 表：按模板填写
- [ ] PDF 字体嵌入（pdflatex 默认已嵌入）
- [ ] 图 1 在灰度打印下可读（当前用色 + 阴影，可接受）

## 六、TechRxiv 预印本要素

| 字段 | 值 |
|---|---|
| Title | 同论文标题 |
| Authors | Yuxiang Yang |
| Affiliation | Guangdong University of Finance and Economics |
| Category | Engineering → Robotics |
| Abstract | 同 PDF |
| DOI | 提交后分配 |

> 预印本可先于 workshop 投稿，不影响 workshop（绝大多数 workshop 接受已预印本）。
> 若目标 workshop 要求"未发表"，预印本通常不算发表，但**投稿前请在该 CFP 里确认**。

---

## 七、时间线

| 时间 | 动作 |
|---|---|
| 本周 | TechRxiv 提交；核对 ICRA 2027 workshop 名单公布日期 |
| 2027-01-31 | 拿到 workshop 名单，筛 1–2 个 |
| 2027-02 | 按 CFP 微调（页数/模板），投稿 |
| 2027-04 | 若中：camera-ready；若不中：转投 RSS workshop 或期刊 |

## 八、每次重新生成后必须做

```powershell
pwsh -File evaluation/paper/build_all.ps1
```

它会重建两个 PDF，并跑 `layout_check.py`：表/图编号是否连续、是否有未编号的
caption、浮动体是否被推离正文、是否落在参考文献之后、页数是否符合预期。
**检查不过就直接 exit 1**，不要提交那一版。

出现过的问题：8 列的表被排成跨双栏的 `table*`，第 3 页顶部被图占了，
表就被推到第 4 页、和参考文献挤在一起——肉眼看得出，但很容易漏。
