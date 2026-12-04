# 文件索引 / File Index

> 每个文件的一句话说明。本文件由 `tools/build_file_index.py` 自动生成，
> 关键文件的说明是人工写的（见脚本里的 `CURATED`），其余来自模块 docstring、
> 文件首行标题或按路径规则推断。

共 **425** 个受版本控制的文件。

## 总览

| 目录 | 文件数 | 内容 |
|---|---|---|
| `evaluation/paper` | 13 | 论文稿、表格与图 |
| `evaluation/research` | 34 | ★ 评测研究（2D） |
| `evaluation/research/results` | 13 | 2D 评测的逐次运行记录 |
| `evaluation/research7d` | 49 | ★ 评测研究（7-DOF） |
| `evaluation/research7d/results7d` | 23 | 7-DOF 逐次运行记录（表与图的唯一真源） |
| `evaluation/research7d/figures7d` | 8 | 7-DOF 生成的图 |
| `evaluation/docs` | 7 | 中文文档 |
| `original-approach` | 29 | 原论文方法 DG-RRT*（UNet 热力图 + RRT* 引导） |
| `original-approach/planners` | 3 | 原方法的规划器实现 |
| `original-approach/models` | 52 | 网络与扩散模型（含训练曲线、checkpoints） |
| `original-approach/losses` | 3 | 损失函数 |
| `original-approach/utils` | 4 | 栅格地图、碰撞检测、几何 |
| `original-approach/data` | 1 | 造数据脚本的输出目录（.pt 不入库） |
| `original-approach/legacy_diffusion` | 6 | 第 0 代：航点数据 + 条件扩散（已淘汰，保留作记录） |
| `original-approach/experiments` | 63 | 原论文的实验结果（json + 收敛曲线） |
| `original-approach/figures` | 89 | 论文与答辩用图 |
| `original-approach/debug_heatmaps` | 9 | 热力图调试产物 |
| `original-approach/debug_plots` | 4 | 调试绘图 |
| `original-approach/ppt_images` | 7 | 答辩 PPT 用图 |
| `tools` | 2 | 工具脚本 |
| `(根目录)` | 6 | — |

## `evaluation/paper`

*论文稿、表格与图*

| 文件 | 说明 |
|---|---|
| `build_tables.py` | ★ 从逐次运行记录重算全部 15 张表（数字不可能与数据不一致） |
| `draft.md` | 中文稿：更详细的推导与写作底稿 |
| `draft_en.md` | ★ 英文稿（投稿版）：10 个结果小节、引用 15 篇 |
| `fig1_decoupling.png` | 论文/答辩用图 |
| `fig2_movingai.png` | 论文/答辩用图 |
| `fig3_pareto.png` | 论文/答辩用图 |
| `fig4_insurance.png` | 论文/答辩用图 |
| `make_figures.py` | ★ 从逐次运行记录重画 4 张图（PDF + PNG） |
| `make_latex.py` | Convert evaluation/paper/draft_en.md into an IEEEtran conference LaTeX file. |
| `README.md` | 投稿排版：IEEEtran 会议格式 |
| `draft_en.pdf` | 图 |
| `draft_en.tex` | 论文 LaTeX 源文件 |
| `tables.md` | 生成的表格（勿手改） |

## `evaluation/research`

*★ 评测研究（2D）*

| 文件 | 说明 |
|---|---|
| `REPRODUCTION_NOTES.md` | ★ 复现已发表方法的完整记录：代码可用性、GPU 配置、结果、踩过的坑 |
| `RESEARCH_NOTE.md` | 后续研究笔记：给 DG-RRT\* 换一个立足点 |
| `analyze.py` | study A 的统计与报告生成 |
| `analyze_f.py` | study F 的统计 |
| `build_movingai_cases.py` | 从公开迷宫筛出可解用例（先筛后评） |
| `calibrate_priors.py` | Calibrate prior sharpness using a task-relevant diagnostic. |
| `configs.py` | 地图与先验的配置定义 |
| `experiments.py` | 主实验（study A）：先验种类 × 地图 × 种子的批量运行 |
| `anytime_a.png` | 论文/答辩用图 |
| `anytime_b.png` | 论文/答辩用图 |
| `bottleneck.png` | 论文/答辩用图 |
| `dose_response.png` | 论文/答辩用图 |
| `mechanism.png` | 论文/答辩用图 |
| `p_sweep.png` | 论文/答辩用图 |
| `harness.py` | ★ 2D 评测框架：把“先验”作为外生变量注入（oracle/corridor/random/flat），并复用未修改的 RRT* |
| `inspect_results.py` | Print a compact view of a results json. |
| `learned_prior.py` | 用 numpy 训练的小型 MLP 先验（无 torch），作为“真正学出来的先验”的旁证 |
| `make_revision.py` | Produce a *corrected copy* of the submitted paper (never touch the original). |
| `methods.py` | 方法定义与工厂函数 |
| `movingai.py` | MovingAI .map/.scen 解析与 100×100 裁剪 |
| `prior_stats.py` | Per-map reference quantities and a diagnostic for each prior. |
| `report.md` | DG-RRT* follow-up — results |
| `report_f.md` | Study F — prior as sampler vs prior as initial solution |
| `repro_nirrt_compare.py` | 复现分析：Neural RRT* vs RRT*（论文表 15） |
| `changelog.txt` | 文本记录 |
| `run_movingai.py` | 公开基准对比：RRT*/Informed/oracle/corridor/random（论文表 9） |
| `smoke.py` | Smoke test: run the repo's own RRT* on a 100x100 map and time it. |
| `study_d.py` | 机制消融 D：先验当采样分布 vs 当初始解 |
| `study_e.py` | 机制消融 E：先验精度的影响 |
| `study_f.py` | 机制消融 F：warm start 与 tube 精修的对比（论文表 2） |
| `tune.py` | Quick map calibration: find parameters where baselines succeed ~100% |
| `validate.py` | Validate the harness: maps solvable? costs plausible? runtime affordable? |
| `verify_revision.py` | Verify the revised copy actually contains the fixes and lost nothing. |
| `更好的方法.md` | ﻿# 更好的方法：诊断、三个已验证的改法、以及没验证但更值钱的方向 |

## `evaluation/research/results`

*2D 评测的逐次运行记录*

| 文件 | 说明 |
|---|---|
| `cache_diversity.json` | 运行记录（36 条） |
| `learned_prior.json` | 配置/结果（2 个键：model_maps, runs…） |
| `learned_prior_model.json` | 配置/结果（6 个键：mu, sd, W1, b1…） |
| `movingai_cases.json` | 运行记录（8 条） |
| `movingai_runs.json` | 运行记录（400 条） |
| `nirrt_reproduction.json` | 配置/结果（2 个键：per_method, tests…） |
| `nirrt_reproduction.md` | 复现结果：Neural RRT\*（作者 U-Net 流水线）vs RRT\* |
| `study_a.json` | 运行记录（1200 条） |
| `study_b.json` | 运行记录（960 条） |
| `study_c.json` | 运行记录（240 条） |
| `study_d.json` | 运行记录（900 条） |
| `study_e.json` | 运行记录（500 条） |
| `study_f.json` | 运行记录（990 条） |

## `evaluation/research7d`

*★ 评测研究（7-DOF）*

| 文件 | 说明 |
|---|---|
| `PREREGISTRATION.md` | 前瞻验证的预注册文件（写在生成任何新数据之前） |
| `README.md` | ★ 7-DOF 完整研究报告（600+ 行，含 5 次失败尝试与每一次结论修正） |
| `analyze7d.py` | Summarise the 7-DOF experiment and draw the comparison figures. |
| `analyze7d_v2.py` | Analyse the v2 7-DOF experiment: 6 scenarios, 30 runs, shortcutting. |
| `analyze_ablation.py` | Analyse the prior-content ablation. |
| `analyze_budget.py` | Does the prior change where the planner ends up, or only how fast it gets there? |
| `analyze_classical.py` | Analyse the classical-baseline comparison. |
| `analyze_equal_time.py` | Analyse the equal-time comparison. |
| `analyze_forward.py` | 前瞻验证的判定（含一个实现错误的如实记录） |
| `analyze_metrics.py` | 四指标的配对比较 |
| `analyze_significance.py` | ★ 全部比较的 bootstrap CI 与 Holm 校正（论文 §4.4） |
| `append_scenarios.py` | 只补生成缺失场景的起终点对，不重写已有结果 |
| `bitstar.py` | BIT*（k-NN 边集 + 惰性边评估）；实现局限见 README §13.1 |
| `calibrate.py` | Calibrate the planning budget: one trial per planner per scenario. |
| `calibrate_slot.py` | 被否决的窄缝几何①：箱体参数扫描 |
| `calibrate_slot2.py` | 被否决的窄缝几何②：竖直窄缝扫描 |
| `check_batch.py` | 脚本（无模块 docstring） |
| `check_solvable.py` | 单场景可解性检验（升级式搜索） |
| `compare_v2_v3.py` | Compare v2 (self-collision off) with v3 (self-collision on). |
| `make_scenarios.py` | 生成 6 个主场景的起终点对 |
| `make_slot_pair.py` | 被否决的窄缝几何③：起终点生成 |
| `planners7d.py` | ★ 7-DOF 规划器：RRT-Connect / RRT* / Informed / 先验精修（warm start + tube） |
| `probe_pybullet.py` | Probe PyBullet: joint structure, collision API, and per-check cost. |
| `problem.py` | ★ 7-DOF 场景与碰撞检测：KUKA iiwa、自碰撞、状态缓存、6 主场景 + 生成的变体 |
| `repair.py` | Path repair utilities: turn an infeasible waypoint sequence into a feasible one. |
| `report7d.md` | 7-DOF results |
| `report7d_v2.md` | 7-DOF v2 results |
| `report7d_v3.md` | 7-DOF: self-collision on (v3) vs off (v2) |
| `report_budget.md` | 先验影响的是【收敛速度】还是【收敛值】？ |
| `report_classical.md` | 最强非学习基线 vs 先验+精修 |
| `report_equal_time.md` | 等时间预算对比：算力该花在先验上还是迭代上？ |
| `report_prior_ablation.md` | 先验内容消融：内容重要，还是只要可行就行？ |
| `run_amortized_prior.py` | Amortised prior: build an offline library of solved queries, then answer new |
| `run_baselines.py` | 主实验：5 规划器 × 6 场景 × 30 种子（论文表 3） |
| `run_budget_scaling.py` | 脚本（无模块 docstring） |
| `run_classical.py` | 最强非学习基线：RRT-Connect 多次重启 + 重短化（论文表 4） |
| `run_equal_time.py` | 预算分配：便宜先验+4k / +12k / 好先验+4k（论文表 6） |
| `run_forward_validation.py` | ★ 前瞻验证：8 个未参与归纳的新场景（论文表 14） |
| `run_insurance.py` | 脚本（无模块 docstring） |
| `run_insurance_suite.py` | 硬场景“保险”实验（论文表 8、11） |
| `run_metrics.py` | 四种代价指标重测：长度/平滑度/时长/避障裕度（论文表 13） |
| `run_oracle_prior.py` | Oracle-prior upper bound in 7-DOF. |
| `run_premium_vs_retries.py` | ★ 等摊销预算的对照：把保险费花在重试上（论文表 10） |
| `run_prior_ablation.py` | 先验内容/质量消融（论文表 5、7） |
| `run_timing.py` | 单进程墙钟计时（论文表 12） |
| `scenarios.json` | 配置/结果（35 个键：sparse_a, sparse_b, cluttered_a, cluttered_b…） |
| `screen_new.py` | Screen a *subset* of scenarios with the cheap classical pipeline. |
| `screen_scenarios.py` | 用经典管线筛场景难度 |
| `validate_problem.py` | Sanity-check the 7-DOF problem before any planning happens. |

## `evaluation/research7d/results7d`

*7-DOF 逐次运行记录（表与图的唯一真源）*

| 文件 | 说明 |
|---|---|
| `amort_library.json` | 配置/结果（3 个键：sparse_a, cluttered_a, wall_a…） |
| `amort_pairs.json` | 配置/结果（3 个键：sparse_a, cluttered_a, wall_a…） |
| `amort_results.json` | 运行记录（30 条） |
| `baselines.json` | 运行记录（300 条） |
| `baselines_v2.json` | 运行记录（900 条） |
| `baselines_v3.json` | 运行记录（900 条） |
| `budget_scaling.json` | 运行记录（144 条） |
| `classical_baseline.json` | 运行记录（720 条） |
| `equal_time.json` | 运行记录（540 条） |
| `equal_time_refs.json` | 配置/结果（6 个键：sparse_a, sparse_b, cluttered_a, cluttered_b…） |
| `forward_validation.json` | 配置/结果（2 个键：priors, runs…） |
| `forward_validation.md` | 前瞻验证结果（预注册于 PREREGISTRATION.md） |
| `insurance.json` | 配置/结果（2 个键：priors, runs…） |
| `insurance_suite.json` | 配置/结果（2 个键：priors, runs…） |
| `metric_dependence.md` | 指标依赖检验：先验+tube 相对基线 |
| `oracle_prior.json` | 配置/结果（2 个键：reference, runs…） |
| `path_metrics.json` | 运行记录（230 条） |
| `premium_vs_retries.json` | 配置/结果（2 个键：budget, runs…） |
| `prior_ablation.json` | 运行记录（900 条） |
| `scenario_screen.json` | 配置/结果（27 个键：sparse_a, sparse_b, cluttered_a, cluttered_b…） |
| `significance.md` | 显著性重算：95% bootstrap CI 与 Holm 校正 |
| `solvability.json` | 配置/结果（5 个键：cluttered_m, cluttered_p, cluttered_q, cluttered_u…） |
| `timing_single.json` | 运行记录（120 条） |

## `evaluation/research7d/figures7d`

*7-DOF 生成的图*

| 文件 | 说明 |
|---|---|
| `budget_scaling.png` | 论文/答辩用图 |
| `classical_baseline.png` | 论文/答辩用图 |
| `dof7_comparison.png` | 论文/答辩用图 |
| `dof7_selfcollision.png` | 论文/答辩用图 |
| `dof7_v2.png` | 论文/答辩用图 |
| `equal_time.png` | 论文/答辩用图 |
| `prior_ablation.png` | 消融实验图 |
| `quality_transfer.png` | 论文/答辩用图 |

## `evaluation/docs`

*中文文档*

| 文件 | 说明 |
|---|---|
| `01-这项科研在做什么.md` | 研究解读：这个项目到底在解决什么问题 |
| `02-代码阅读与改造路线.md` | 代码阅读顺序与改造路线 |
| `02b-更好的方法.md` | 对原方法的改进设想 |
| `03-仓库整理方案.md` | 目录整理方案（tools/reorganize.py 的说明） |
| `04-代码问题清单.md` | 代码问题清单与修复记录 |
| `05-论文终稿核对.md` | 论文终稿与仓库结果的一致性核对 |
| `06-总结-先验到底买什么.md` | ★ 一页纸结论：先验买到什么、三次假设反转 |

## `original-approach`

*原论文方法 DG-RRT*（UNet 热力图 + RRT* 引导）*

| 文件 | 说明 |
|---|---|
| `HISTORY.md` | 原方法的脚本谱系与命名对照 |
| `RESEARCH_NOTE.md` | 后续研究笔记：给 DG-RRT\* 换一个立足点 |
| `config_reproduction.py` | DG-RRT* Paper Reproduction — Parameter Configuration File |
| `data_add_ends.py` | Add start/goal coordinates to existing training data by matching obstacle layouts. |
| `data_heatmap_3maps.py` | Generate 32x32 training data: Informed RRT* paths → Gaussian heatmaps. |
| `data_heatmap_3maps_ends.py` | Regenerate training data v2: includes start/goal coordinates for FiLM conditioning. |
| `data_heatmap_varied.py` | A+C Dataset Generation: diverse maps × diverse start/goal pairs, optimal path only. |
| `data_pathmask.py` | Generate path-mask training data using Informed RRT* paths. |
| `data_pathmask_gauss.py` | Generate path-mask v2 training data with Gaussian disk masks (radius=1.0). |
| `diag_bottleneck.py` | Deep diagnosis: data quality, loss, model predictions. |
| `diag_heatmap_diffusion.py` | Diagnose diffusion heatmap quality: old vs new model on hard maps. |
| `diag_heatmap_metrics.py` | Deep heatmap analysis with mask-aware metrics. |
| `diag_heatmap_vs_gt.py` | Comprehensive heatmap validation: UNet_Medium direct regression vs Gaussian ground truth. |
| `diffusion_utils.py` | DDPM beta schedule and DDIM sampling utilities. |
| `eval_ablation_ddpm.py` | Step 6: DDPM diffusion model comparison experiment. |
| `eval_ablation_p03.py` | Ablation experiment: RRT* vs Informed RRT* vs DG-RRT* with p=0.3. |
| `eval_ablation_unet.py` | Step 6: Final ablation with UNet_Medium direct regression model. |
| `eval_attention_adaptive.py` | Final evaluation: attention UNet + obstacle loss + adaptive sampling (p=0.1→0.5). |
| `eval_extreme_quick.py` | Quick verify: extreme_narrow DG-RRT* (skeletonize + ellipse) vs Informed RRT*. |
| `eval_multimap.py` | Multi-dimensional evaluation: DG-RRT* vs RRT* on 3 maps. |
| `eval_reproduction_3maps.py` | Step 4: Full reproduction experiments. |
| `fig_convergence.py` | Generate Figure 4: Convergence curves from actual experimental data (50 runs). |
| `paper_revision_prompt.txt` | 文本记录 |
| `train_ddpm_3maps.py` | Train DDPM diffusion model on 32x32 heatmap data. |
| `train_unet_3maps.py` | Train UNet_Medium on 32x32 heatmap prediction (direct, no diffusion). |
| `train_unet_3maps_film.py` | Train UNet_Medium with FiLM condition on start/goal coordinates. |
| `train_unet_attention.py` | Train upgraded UNet with condition FiLM + obstacle-aware loss. |
| `train_unet_varied.py` | Train pure UNet_Medium for obstacle-map → heatmap regression. |
| `train_unet_varied_film.py` | Train UNet_Medium WITH FiLM condition on A+C diverse start/goal data. |

## `original-approach/planners`

*原方法的规划器实现*

| 文件 | 说明 |
|---|---|
| `__init__.py` | 包的导出入口 |
| `diffusion_guided_rrt_star.py` | DG-RRT*：只重写 _random_sample 与 plan 的主循环，其余复用基线 |
| `rrt_star_base.py` | RRT* 基线：采样→最近邻→steer→碰撞→选父→rewire→回溯 |

## `original-approach/models`

*网络与扩散模型（含训练曲线、checkpoints）*

| 文件 | 说明 |
|---|---|
| `README.md` | models/ —— 网络定义与训练记录 |
| `__init__.py` | 包的导出入口 |
| `training_history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `val_epoch_0005.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0010.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0020.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0030.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0040.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0050.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0060.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0070.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0080.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0090.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0100.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0110.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0120.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0130.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0140.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0150.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0160.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0170.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0180.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0190.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0200.png` | 训练曲线 / 权重检查点 |
| `training_history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `val_epoch_0010.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0020.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0030.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0040.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0050.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0060.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0090.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0100.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0120.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0140.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0150.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0160.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0180.png` | 训练曲线 / 权重检查点 |
| `val_epoch_0200.png` | 训练曲线 / 权重检查点 |
| `training_history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `training_history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `diffusion.py` | DDPM 训练与采样（已废弃；记录“扩散不如直接回归”这一结论） |
| `diffusion_unet.py` | 扩散模型用的 UNet 变体（已废弃） |
| `history.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `history_hattention.json` | 配置/结果（2 个键：train_loss, val_loss…） |
| `history.json` | 配置/结果（3 个键：train_loss, val_loss, val_dice…） |
| `history.json` | 配置/结果（3 个键：train_loss, val_loss, val_dice…） |
| `unet.py` | 早期 CondUNet 变体（已废弃，保留作对照） |
| `unet_32.py` | ★ UNet_Medium（13.7M 参数），最终使用的热力图回归网络 |
| `unet_light.py` | 早期轻量 UNet 变体（已废弃） |
| `unet_pure.py` | UNet_Medium (pure regression): ResNet-style encoder-decoder with SE bottleneck. |

## `original-approach/losses`

*损失函数*

| 文件 | 说明 |
|---|---|
| `__init__.py` | 损失函数导出 |
| `dice_bce.py` | Dice + BCE loss for diffusion model training. |
| `dice_bce_balanced.py` | Balanced Dice + BCE loss with obstacle-aware penalty for heatmap prediction. |

## `original-approach/utils`

*栅格地图、碰撞检测、几何*

| 文件 | 说明 |
|---|---|
| `__init__.py` | 包的导出入口 |
| `collision.py` | Collision detection on occupancy grids. |
| `geometry.py` | 几何工具：距离、steer、插值 |
| `grid_map.py` | 栅格地图、障碍物膨胀、碰撞检测（Bresenham） |

## `original-approach/data`

*造数据脚本的输出目录（.pt 不入库）*

| 文件 | 说明 |
|---|---|
| `README.md` | data/ —— 训练数据的输出目录 |

## `original-approach/legacy_diffusion`

*第 0 代：航点数据 + 条件扩散（已淘汰，保留作记录）*

| 文件 | 说明 |
|---|---|
| `README.md` | 第 0 代：航点数据 + 条件扩散（已被淘汰，保留作记录） |
| `generate_waypoint_data.py` | Generate training data by running RRT* / Informed-RRT* on benchmark maps. |
| `metadata.json` | 配置/结果（10 个键：maps, augment_std, num_augment, runs_per_map…） |
| `train_diffusion.py` | Training script for the conditional diffusion path planner. |
| `train_path_mask.py` | Train diffusion model on path-mask data (tight radius-0.5 masks). |
| `train_path_mask_v2.py` | Train upgraded diffusion model on v2 path-mask data. |

## `original-approach/experiments`

*原论文的实验结果（json + 收敛曲线）*

| 文件 | 说明 |
|---|---|
| `README.md` | experiments/ · 实验结果 |
| `__init__.py` | 包的导出入口 |
| `ac_results.json` | 配置/结果（9 个键：narrow_passage/RRT*, narrow_passage/Informed RRT*, narrow_passage/DG-RRT* (ours), maze/RRT*…） |
| `adaptive_p_comparison.py` | Step 5: Adaptive p_guidance (0.3 -> 0.8 linear ramp after first path). |
| `conv_extreme_narrow.png` | 论文/答辩用图 |
| `conv_maze.png` | 论文/答辩用图 |
| `conv_narrow_passage.png` | 论文/答辩用图 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `convergence_ddpm_extreme_narrow.png` | 收敛曲线 |
| `convergence_ddpm_maze.png` | 收敛曲线 |
| `convergence_ddpm_narrow_passage.png` | 收敛曲线 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `convergence_cluttered.png` | 收敛曲线 |
| `convergence_empty.png` | 收敛曲线 |
| `convergence_extreme_narrow.png` | 收敛曲线 |
| `convergence_maze.png` | 收敛曲线 |
| `convergence_narrow_passage.png` | 收敛曲线 |
| `convergence_simple.png` | 收敛曲线 |
| `convergence_cluttered.png` | 收敛曲线 |
| `convergence_empty.png` | 收敛曲线 |
| `convergence_extreme_narrow.png` | 收敛曲线 |
| `convergence_maze.png` | 收敛曲线 |
| `convergence_narrow_passage.png` | 收敛曲线 |
| `convergence_simple.png` | 收敛曲线 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `convergence_extreme_narrow.png` | 收敛曲线 |
| `convergence_maze.png` | 收敛曲线 |
| `convergence_narrow_passage.png` | 收敛曲线 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `final_comparison.py` | Final comparison: RRT* vs Informed RRT* vs DG-RRT* (old) vs DG-RRT* (new). |
| `convergence_cluttered.png` | 收敛曲线 |
| `convergence_empty.png` | 收敛曲线 |
| `convergence_extreme_narrow.png` | 收敛曲线 |
| `convergence_maze.png` | 收敛曲线 |
| `convergence_narrow_passage.png` | 收敛曲线 |
| `convergence_simple.png` | 收敛曲线 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `conv_extreme_narrow.png` | 论文/答辩用图 |
| `conv_maze.png` | 论文/答辩用图 |
| `conv_narrow_passage.png` | 论文/答辩用图 |
| `results.json` | 配置/结果（1 个键：maps…） |
| `p03_comparison.py` | Focused comparison on 3 hard maps: p_guidance=0.05 vs p_guidance=0.3. |
| `conv_extreme_narrow.png` | 论文/答辩用图 |
| `conv_maze.png` | 论文/答辩用图 |
| `conv_narrow_passage.png` | 论文/答辩用图 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `path_mask_comparison.py` | Step 4: Compare DG-RRT* with path-mask model + ellipse constraint. |
| `conv_extreme_narrow.png` | 论文/答辩用图 |
| `conv_maze.png` | 论文/答辩用图 |
| `conv_narrow_passage.png` | 论文/答辩用图 |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `figure4_convergence.pdf` | 收敛曲线 |
| `figure4_convergence.png` | 收敛曲线 |
| `results.json` | 配置/结果（2 个键：config, maps…） |
| `results.json` | 配置/结果（2 个键：maps, config…） |
| `results_grid.json` | 配置/结果（4 个键：maps, config, combinations, baselines…） |
| `run_ac_experiments.py` | Full experiment reproduction: 3 standard maps × 50 trials × 2000 iterations. |
| `run_comparison.py` | Empirical comparison of RRT* variants on benchmark planning maps. |
| `v2_final_comparison.py` | Final comparison: upgraded UNet v2 model vs baselines. |
| `conv_extreme_narrow.png` | 论文/答辩用图 |
| `conv_maze.png` | 论文/答辩用图 |
| `conv_narrow_passage.png` | 论文/答辩用图 |
| `results.json` | 配置/结果（2 个键：maps, config…） |

## `original-approach/figures`

*论文与答辩用图*

| 文件 | 说明 |
|---|---|
| `convergence_all.pdf` | 收敛曲线 |
| `convergence_all_v2.pdf` | 收敛曲线 |
| `convergence_extreme_narrow_v2.pdf` | 收敛曲线 |
| `convergence_maze_v2.pdf` | 收敛曲线 |
| `convergence_narrow_passage_v2.pdf` | 收敛曲线 |
| `convergence_p03_extreme_narrow.png` | 论文 Figure 4 的收敛曲线（p=0.3） |
| `convergence_p03_maze.png` | 论文 Figure 4 的收敛曲线（p=0.3） |
| `convergence_p03_narrow_passage.png` | 论文 Figure 4 的收敛曲线（p=0.3） |
| `data_diagnosis.png` | 论文/答辩用图 |
| `dg_rrt_algorithm.pdf` | 论文/答辩用图 |
| `dg_rrt_algorithm.tex` | 论文 LaTeX 源文件 |
| `dg_rrt_algorithm_v2.aux` | LaTeX 编译产物（可安全删除） |
| `dg_rrt_algorithm_v2.pdf` | 论文/答辩用图 |
| `dg_rrt_algorithm_v2.tex` | 论文 LaTeX 源文件 |
| `dg_rrt_algorithm_v3.aux` | LaTeX 编译产物（可安全删除） |
| `dg_rrt_algorithm_v3.pdf` | 论文/答辩用图 |
| `dg_rrt_algorithm_v3.tex` | 论文 LaTeX 源文件 |
| `draw_maps.py` | Generate 32×32 academic-quality map schematics for DG-RRT* project. |
| `draw_maps_final.py` | Generate 3 academic-quality 32×32 grid maps for DG-RRT*. |
| `draw_maps_v2.py` | Generate 32×32 academic-quality map schematics — Branded Academic style. |
| `extreme_narrow_map.png` | 论文/答辩用图 |
| `extreme_narrow_map_optimized.pdf` | 论文/答辩用图 |
| `extreme_narrow_map_optimized.png` | 论文/答辩用图 |
| `fig4_convergence_ac.png` | 收敛曲线 |
| `fig5_heatmap_ac.png` | 热力图可视化 |
| `figure4_convergence_combined.pdf` | 收敛曲线 |
| `figure4_convergence_combined.png` | 收敛曲线 |
| `figure4_convergence_extreme_narrow.pdf` | 收敛曲线 |
| `figure4_convergence_maze.pdf` | 收敛曲线 |
| `figure4_convergence_narrow_passage.pdf` | 收敛曲线 |
| `figure5_heatmap_comparison.pdf` | 热力图可视化 |
| `figure5_heatmap_comparison.png` | 热力图可视化 |
| `formula1.aux` | LaTeX 编译产物（可安全删除） |
| `formula1.pdf` | 论文/答辩用图 |
| `formula1.tex` | 论文 LaTeX 源文件 |
| `formula1_problem.aux` | LaTeX 编译产物（可安全删除） |
| `formula1_problem.pdf` | 论文/答辩用图 |
| `formula1_problem.tex` | 论文 LaTeX 源文件 |
| `formula2.aux` | LaTeX 编译产物（可安全删除） |
| `formula2.pdf` | 论文/答辩用图 |
| `formula2.tex` | 论文 LaTeX 源文件 |
| `formula2_sampling.aux` | LaTeX 编译产物（可安全删除） |
| `formula2_sampling.pdf` | 论文/答辩用图 |
| `formula2_sampling.tex` | 论文 LaTeX 源文件 |
| `formula2_v2.aux` | LaTeX 编译产物（可安全删除） |
| `formula2_v2.pdf` | 论文/答辩用图 |
| `formula2_v2.tex` | 论文 LaTeX 源文件 |
| `formula3.aux` | LaTeX 编译产物（可安全删除） |
| `formula3.pdf` | 论文/答辩用图 |
| `formula3.tex` | 论文 LaTeX 源文件 |
| `formula3_gaussian.aux` | LaTeX 编译产物（可安全删除） |
| `formula3_gaussian.pdf` | 论文/答辩用图 |
| `formula3_gaussian.tex` | 论文 LaTeX 源文件 |
| `formula3_v2.aux` | LaTeX 编译产物（可安全删除） |
| `formula3_v2.pdf` | 论文/答辩用图 |
| `formula3_v2.tex` | 论文 LaTeX 源文件 |
| `formula4.aux` | LaTeX 编译产物（可安全删除） |
| `formula4.pdf` | 论文/答辩用图 |
| `formula4.tex` | 论文 LaTeX 源文件 |
| `formula4_loss.aux` | LaTeX 编译产物（可安全删除） |
| `formula4_loss.pdf` | 论文/答辩用图 |
| `formula4_loss.tex` | 论文 LaTeX 源文件 |
| `formula4_v2.aux` | LaTeX 编译产物（可安全删除） |
| `formula4_v2.pdf` | 论文/答辩用图 |
| `formula4_v2.tex` | 论文 LaTeX 源文件 |
| `generate_ac_figures.py` | Generate paper Figure 4 (convergence curves) and Figure 5 (heatmap comparison). |
| `generate_convergence.py` | 脚本（无模块 docstring） |
| `heatmap_guidance.pdf` | 热力图可视化 |
| `heatmap_metrics.json` | 配置/结果（3 个键：narrow_passage, maze, extreme_narrow…） |
| `math_commands.tex` | 论文 LaTeX 源文件 |
| `maze_map.pdf` | 论文/答辩用图 |
| `maze_map.png` | 论文/答辩用图 |
| `maze_map_optimized.pdf` | 论文/答辩用图 |
| `maze_map_optimized.png` | 论文/答辩用图 |
| `narrow_passage_map.pdf` | 论文/答辩用图 |
| `narrow_passage_map.png` | 论文/答辩用图 |
| `narrow_passage_map_optimized.pdf` | 论文/答辩用图 |
| `narrow_passage_map_optimized.png` | 论文/答辩用图 |
| `prediction_diagnosis.png` | 论文/答辩用图 |
| `render_maps.html` | （无说明） |
| `render_with_edge.js` | （无说明） |
| `system_framework.aux` | LaTeX 编译产物（可安全删除） |
| `system_framework.pdf` | 论文/答辩用图 |
| `system_framework.tex` | 论文 LaTeX 源文件 |
| `table_comparison.aux` | LaTeX 编译产物（可安全删除） |
| `table_comparison.pdf` | 论文/答辩用图 |
| `table_comparison.tex` | 论文 LaTeX 源文件 |
| `unet_architecture.pdf` | 论文/答辩用图 |
| `unet_architecture.tex` | 论文 LaTeX 源文件 |

## `original-approach/debug_heatmaps`

*热力图调试产物*

| 文件 | 说明 |
|---|---|
| `mean_std_new_model.png` | 图 |
| `mean_std_old_model.png` | 图 |
| `overlay_new_model.png` | 图 |
| `overlay_old_model.png` | 图 |
| `metrics.json` | 配置/结果（2 个键：narrow_passage, extreme_narrow…） |
| `mean_std_new_model.png` | 图 |
| `mean_std_old_model.png` | 图 |
| `overlay_new_model.png` | 图 |
| `overlay_old_model.png` | 图 |

## `original-approach/debug_plots`

*调试绘图*

| 文件 | 说明 |
|---|---|
| `data_distribution_cluttered.png` | 图 |
| `data_distribution_extreme_narrow.png` | 图 |
| `data_distribution_maze.png` | 图 |
| `data_distribution_narrow_passage.png` | 图 |

## `original-approach/ppt_images`

*答辩 PPT 用图*

| 文件 | 说明 |
|---|---|
| `algorithm.png` | 图 |
| `convergence.png` | 收敛曲线 |
| `framework.png` | 图 |
| `narrow_passage_map.png` | 图 |
| `table.png` | 图 |
| `table_full.png` | 图 |
| `unet_arch.png` | 图 |

## `tools`

*工具脚本*

| 文件 | 说明 |
|---|---|
| `build_file_index.py` | Generate FILE_INDEX.md: a one-line description for every tracked file. |
| `reorganize.py` | 目录整理脚本（幂等、只移动不删除、可回滚）；尚未对真实仓库执行 |

## 根目录脚本

| 文件 | 说明 |
|---|---|
| `.gitignore` | （无说明） |
| `FILE_INDEX.md` | 本文件：每个文件的一句话说明（自动生成） |
| `README.md` | 项目主页：这是什么、关键结果、目录导航（先读这个） |
| `REPRODUCE.md` | 复现指南：两条线（原方法 / 评测研究）的完整命令与常见坑 |
| `requirements-research.txt` | 评测研究依赖（**不需要 torch**，仅 numpy/scipy/matplotlib/pybullet） |
| `requirements.txt` | 原方法依赖（训练需要 torch） |
