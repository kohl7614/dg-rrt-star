# 复现指南

两条线，**互不依赖**：原论文方法需要 torch 与训练；评测研究只需要 CPU。

```bash
pip install -r requirements.txt            # 原方法（训练/推理）
pip install -r requirements-research.txt   # 评测研究（无 torch）
```

本机验证环境：Python 3.10.11、numpy 1.26.4、scipy 1.10.1、matplotlib 3.7.2、
scikit-image 0.25.2、pybullet 3.2.7、24 逻辑核。

---

## A. 评测研究（推荐先跑这条）

### A1. 2D 栅格（论文表 1–2）

```bash
cd research
python experiments.py --study all --workers 10    # 约 20–40 分钟
python analyze.py
```
产出：`research/results/study_a.json`、`report.md`。

**逐次运行记录是唯一真源**：表 1–2 的数字由 `paper/build_tables.py` 从这里重算，
不手抄。

### A2. 公开基准 MovingAI（论文表 9 / 图 2）

地图不在仓库里（9 MB，且有独立许可），按下面下载：

```bash
mkdir -p data/movingai && cd data/movingai
curl -sSLO https://movingai.com/benchmarks/maze/maze-map.zip
curl -sSLO https://movingai.com/benchmarks/maze/maze-scen.zip
unzip -q maze-map.zip -d maze && unzip -q maze-scen.zip -d maze_scen
```

然后（**先筛可解用例，再做对比**——512×512 迷宫比自造地图难得多）：

```bash
cd research
python build_movingai_cases.py --widths 8 --maps-per-width 3 --target 8
python run_movingai.py --runs 10 --workers 8
```

产出：`research/results/movingai_cases.json`、`movingai_runs.json`。

### A3. 7-DOF 机械臂（论文表 3–8 / 图 1、3、4）

```bash
cd research7d
python make_scenarios.py                 # 生成 6 个主场景（约 3 分钟）

python run_baselines.py    --runs 30 --workers 9   # 表 3   ~40 分钟
python run_classical.py    --runs 30 --workers 9   # 表 4   ~4 分钟
python run_prior_ablation.py --runs 30 --workers 7 # 表 5/7 ~35 分钟
python run_equal_time.py   --runs 30 --workers 9   # 表 6   ~25 分钟
```

**硬场景套件**（表 8 / 图 4）需要先筛场景、再验可解性：

```bash
python screen_scenarios.py                 # 27 个场景的经典管线成功率
python check_batch.py cluttered_m cluttered_p cluttered_q   # 可解性
python run_insurance_suite.py --runs 30 --workers 8         # ~8 分钟
```

### A4. 表格与图

```bash
python paper/build_tables.py     # 9 张表 -> paper/tables.md
python paper/make_figures.py     # 4 张图 -> paper/figures/*.pdf|png
```

两者都**只读逐次运行记录**，因此不可能与实验数据不一致。

---

## B. 原论文方法（DG-RRT\*）

```bash
python data/generate_training_data.py     # 造热力图标签
python train/train_heatmap.py             # 训练 UNet
python experiments/...                    # 见 experiments/ 与 config_reproduction.py
```

参数以 `config_reproduction.py` 为唯一真源；论文数字见 `experiments/final_32_results/`
与 `paper/prompt/`。

---

## C. 常见坑

| 现象 | 原因 |
|---|---|
| `ImportError: torch` | 只跑评测研究时不该装 torch；请用 `requirements-research.txt` |
| `pip install ompl` 失败 | OMPL 没有 Windows / CPython 3.10 的 wheel，本项目因此用 PyBullet |
| 7-DOF 单次状态检查 ~31 µs，开自碰撞后 ~169 µs | 自碰撞用 URDF 网格检测，成本高但必要 |
| 图/表数字变了 | 说明有人改了运行记录；重跑对应实验并重新生成，不要手改 `tables.md` |
| `git add` 后图没进仓库 | 仓库的 sparse-checkout 排除了 `**/*.png`，需要 `git add --sparse` |
