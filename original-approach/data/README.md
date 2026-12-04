# data/ —— 训练数据的输出目录

这个目录**不是**源码目录，而是各造数据脚本的**输出位置**。
里面的 `.pt` / `.npz` 文件不纳入版本控制（体积大且可重新生成）。

## 谁会往这里写

| 脚本（在上一级目录） | 产出 |
|---|---|
| `data_heatmap_3maps.py` | `final_32_train.pt`、`final_32_val.pt` |
| `data_heatmap_3maps_ends.py` | `final_32_train_v2.pt`、`final_32_val_v2.pt` |
| `data_heatmap_varied.py` | `final_32_ac_train.pt`、`final_32_ac_val.pt` |
| `data_pathmask.py` | `path_mask_train.pt`、`path_mask_val.pt` |
| `data_pathmask_gauss.py` | `path_mask_v2_train.pt`、`path_mask_v2_val.pt` |
| `data_add_ends.py` | 给已有 `.pt` 补起终点坐标（原地生成 `_v2`）|
| `legacy_diffusion/generate_waypoint_data.py` | `train_data.npz`（第 0 代的航点数据）|

## 谁来读

`train_*.py`（六个训练脚本）与 `diag_bottleneck.py` 按相对路径 `data/xxx.pt` 读取，
**因此必须在 `original-approach/` 目录下运行**，否则找不到文件。

## 注意

这些脚本**不会**自动创建 `data/`。如果这个目录被删除，先重建：

```bash
cd original-approach
mkdir -p data
```

然后重跑对应的造数据脚本。
