p="README.md"
s=open(p,encoding="utf-8").read()
anchor="## 3. 快速开始"
nav = '''### 2.1 根目录脚本导航

原方法的开发过程中在根目录留下了 33 个脚本（未移动，避免破坏相对路径导入）。按用途分组：

| 用途 | 脚本 | 说明 |
|---|---|---|
| **参数真源** | `config_reproduction.py` | 论文参数唯一来源，改参数只改这里 |
| **造数据** | `gen_data_final_32.py`、`gen_data_v3.py`、`gen_data_ac.py`、`gen_path_mask_v2.py`、`generate_path_mask_data.py`、`add_conditions_to_data.py` | Informed RRT\\* 路径 → 高斯热力图标签；后期版本加入起终点条件 |
| **训练** | `train_final_32.py`（最终）、`train_v2_final.py`、`train_ac.py`、`train_ac_film.py`、`train_final_hattention.py`、`train_ddpm_32.py`（已废弃的扩散路线） | UNet_Medium 13.7M 参数，Dice+BCE |
| **评测** | `eval_multi_dim.py`、`eval_extreme_quick.py`、`eval_final_hattention.py` | 与 RRT\\* / Informed RRT\\* 对比 |
| **消融** | `run_ablation.py`、`run_ablation_final_32.py`、`run_ablation_ddpm_32.py` | 采样概率 p、模型类型、扩散 vs 回归 |
| **诊断** | `diagnose_bottleneck.py`、`diagnose_heatmap.py`、`analyze_heatmaps.py`、`validate_heatmap_final.py` | 数据质量、损失、热力图指标 |
| **出图** | `generate_figure4_convergence.py` | 论文 Figure 4 收敛曲线 |
| **废弃但保留** | `diffusion_utils.py` | DDPM/DDIM 工具，记录"扩散不如直接回归"这一结论 |

> 这些脚本是原论文的历史产物，命名与目录不统一；`tools/reorganize.py` 可以把它们
> 归到子包里（幂等、只移动、可回滚），但**尚未对真实仓库执行**——它需要你先 dry-run。

'''
s = s.replace(anchor, nav + anchor, 1)
open(p,"w",encoding="utf-8").write(s)
print("navigation table added")
