# 复现指南

仓库分两部分，**互不依赖**：

| 部分 | 目录 | 依赖 | 需要 GPU？ |
|---|---|---|---|
| ② 评测研究（主体） | `evaluation/` | `requirements-research.txt` | 不需要 |
| ① 原方法 DG-RRT\* | `original-approach/` | `requirements.txt`（torch） | 训练时需要 |

```bash
pip install -r requirements-research.txt   # 评测研究
pip install -r requirements.txt            # 原方法（训练/推理）
```

本机验证环境：Python 3.10.11、numpy 1.26.4、scipy 1.10.1、matplotlib 3.7.2、
scikit-image 0.25.2、pybullet 3.2.7、24 逻辑核；GPU 为 RTX 5060 Laptop（sm_120，需 cu128 torch）。

---

## A. 评测研究（推荐先跑这条）

### A1. 2D 栅格（论文表 1–2）

```bash
cd evaluation/research
python experiments.py --study all --workers 10    # 约 20–40 分钟
python analyze.py
```

产出：`evaluation/research/results/study_a.json`、`report.md`。
**逐次运行记录是唯一真源**——表 1–2 由 `build_tables.py` 从这里重算，不手抄。

### A2. 公开基准 MovingAI（论文表 9 / 图 2）

地图不在仓库里（约 9 MB，且有独立许可），先下载：

```bash
mkdir -p data/movingai && cd data/movingai
curl -sSLO https://movingai.com/benchmarks/maze/maze-map.zip
curl -sSLO https://movingai.com/benchmarks/maze/maze-scen.zip
unzip -q maze-map.zip -d maze && unzip -q maze-scen.zip -d maze_scen
```

然后（**先筛可解用例，再做对比**——512×512 迷宫比自造地图难得多）：

```bash
cd evaluation/research
python build_movingai_cases.py --widths 8 --maps-per-width 3 --target 8
python run_movingai.py --runs 10 --workers 8
```

### A3. 7-DOF 机械臂（论文表 3–8、10–14 / 图 1、3、4）

```bash
cd evaluation/research7d
python make_scenarios.py                            # 生成 6 个主场景（约 3 分钟）

python run_baselines.py    --runs 30 --workers 9    # 表 3    ~40 分钟
python run_classical.py    --runs 30 --workers 9    # 表 4    ~4 分钟
python run_prior_ablation.py --runs 30 --workers 7  # 表 5/7  ~35 分钟
python run_equal_time.py   --runs 30 --workers 9    # 表 6    ~25 分钟
python run_timing.py 5                              # 表 12   ~10 分钟
python run_metrics.py --seeds 10 --workers 8        # 表 13   ~15 分钟
```

**硬场景套件**（表 8、11、10）：

```bash
python screen_scenarios.py                          # 27 个场景的经典管线成功率
python check_batch.py cluttered_m cluttered_p cluttered_q   # 可解性
python run_insurance_suite.py --runs 30 --workers 8 # ~8 分钟
python run_premium_vs_retries.py --runs 30 --workers 8      # ~5 分钟
```

**前瞻验证**（表 14，预注册见 `PREREGISTRATION.md`）：

```bash
python run_forward_validation.py --runs 30 --workers 8
python analyze_forward.py
```

### A4. 统计与表格

```bash
python evaluation/research7d/analyze_significance.py   # bootstrap CI + Holm -> significance.md
python evaluation/paper/build_tables.py                # 15 张表 -> tables.md
python evaluation/paper/make_figures.py                # 4 张图 -> figures/*.pdf|png
```

三者都**只读逐次运行记录**，因此不可能与实验数据不一致。

### A5. 论文排版（可选，需要 TeX Live）

```bash
cd evaluation/paper
python make_latex.py                  # md -> submission/draft_en.tex + 复制图
cd submission && pdflatex draft_en.tex && pdflatex draft_en.tex
```

产出 6 页 IEEE 会议双栏 PDF。生成器的行为与三个已知坑见
[`evaluation/paper/submission/README.md`](evaluation/paper/submission/README.md)。

### A6. 复现已发表方法（可选，需要 GPU）

前置：`torch>=2.7`（cu128，支持 sm_120）+ `torchvision` 匹配版本。

```bash
# 1) 取作者代码（MIT）：https://github.com/tedhuang96/nirrt_star
# 2) 生成数据（240/40/60 场景，224×224）
python generate_random_world_env_2d.py
# 3) 训练 U-Net（RTX 5060 上约 17 秒/epoch）
NIRRT_EPOCHS=100 python train_unet.py
# 4) 评测
python eval_planning_2d.py -p rrt_star   -n none --device cpu  --problem random_2d --num_problems 30
python eval_planning_2d.py -p nrrt_star  -n unet --device cuda --problem random_2d --num_problems 30
# 5) 分析
python evaluation/research/repro_nirrt_compare.py      # 表 15
```

详见 [`evaluation/research/REPRODUCTION_NOTES.md`](evaluation/research/REPRODUCTION_NOTES.md)（含三个 Windows 坑）。

---

## B. 原论文方法（DG-RRT\*）

> ⚠️ 脚本用相对路径读写 `data/`、`experiments/`、`figures/`，**必须在 `original-approach/` 内运行**。

```bash
cd original-approach

python data_heatmap_3maps.py        # ① 造数据：3 图 × 1500 次 Informed RRT* → 32×32 热力图
python train_unet_3maps.py          # ② 训练论文最终模型（UNet_Medium 直接回归）
python eval_reproduction_3maps.py   # ③ 完整对比：4 方法 × 50 次 × 2000 迭代（Figure 4）
python diag_heatmap_vs_gt.py        # ④ 热力图质量对比（Figure 5）
```

参数以 `config_reproduction.py` 为唯一真源；论文数字见 `experiments/final_32_results/`
与 `paper_revision_prompt.txt`。

其余脚本是四条演化线（扩散 → 直接回归 → FiLM → 注意力/自适应 p）的探索记录，
**每个脚本读什么、写什么、属于哪条线**，见 [`original-approach/HISTORY.md`](original-approach/HISTORY.md)。

更早的第 0 代（航点数据 + 条件扩散）收在 [`original-approach/legacy_diffusion/`](original-approach/legacy_diffusion/README.md)，
包括它的数据生成器、三个扩散训练器和一份 `metadata.json`——被淘汰的原因是
少步 DDIM 重建热力图会累积误差。

`original-approach/data/` 只是造数据脚本的**输出目录**（里面的 `.pt` 不入库），
详见该目录的 `README.md`。

---

## C. 常见坑

| 现象 | 原因 |
|---|---|
| `ImportError: torch` | 只跑评测研究时不需要 torch；用 `requirements-research.txt` |
| 原方法报“找不到 data/…” | 必须在 `original-approach/` 目录内运行 |
| `pip install ompl` 失败 | OMPL 没有 Windows / CPython 3.10 的 wheel，本项目因此用 PyBullet |
| torch 装不上 / `cuda.is_available()` 为 False | RTX 50 系（sm_120）需要 cu128 构建；旧版 torch 不支持 |
| 7-DOF 单次状态检查 ~31 µs，开自碰撞后 ~169 µs | 自碰撞用 URDF 网格检测，成本高但必要 |
| 图/表数字变了 | 说明有人改了运行记录；重跑对应实验并重新生成，不要手改 `tables.md` |
| `git add` 后图没进仓库 | 若仓库启用了 sparse-checkout 且排除 `**/*.png`，需要 `git add --sparse` |
| 文件名显示成 `\350\277\231...` | `git config core.quotepath false` |
