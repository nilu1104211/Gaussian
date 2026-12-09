# 八网络统一测试：PU-Gaussian 传统指标 + 五项流体指标

默认网络为 RepKPU、PU-CRN、Grad-PU、ANCF-Net、PointPAD、PSCU、PU-DT、PU-GAT。
每帧输入2048点、预测8192点；完整测试集为10条序列、732帧。先逐帧计算，再在序列内平均，最后对序列等权平均。

## 服务器运行

```bash
conda activate scdata-v3
cd /home/zk/Gaussian
git pull --ff-only origin main
bash compare/phys_liquid/run_unified_test.sh --workers 4
```

只检查数据清单、完成状态、权重哈希、训练源码指纹和将使用的预测目录，不启动推理：

```bash
bash compare/phys_liquid/run_unified_test.sh --preflight-only
```

程序默认复用以下目录中与当前 best 权重、配置、输入清单一致且已完整完成的预测：

- 当前统一测试输出目录。
- `compare/phys-liquid-runs/20261209_fluid_added_three_best`。
- `compare/phys-liquid-runs/20261204_fluid_four_best`。

缺少预测的网络会先各检查一帧；所有缺少的网络通过后，才依次进行完整推理。已有预测只用于节省重复推理，八个网络的指标仍在同一次评价中计算。没有完成的旧任务不作为完整预测复用。

其他位置的旧预测可额外指定：

```bash
bash compare/phys_liquid/run_unified_test.sh \
  --reuse-run /home/zk/Gaussian/compare/phys-liquid-runs/other_completed_run \
  --workers 4
```

数据及新输出目录可指定：

```bash
bash compare/phys_liquid/run_unified_test.sh \
  --data /home/zk/fluid_resampling/processed/test_full_boundary_2048_8192_v1 \
  --output /home/zk/Gaussian/compare/phys-liquid-runs/fluid_unified_best_v1 \
  --workers 4
```

中断后执行同一条命令继续。续跑时固定脚本、权重、数据和参评集合。`--limit 3` 仅用于诊断，输出目录自动加 `_diagnostic_3`，不能作为全量结果。

## 主结果表的八项指标

| 列 | 定义及坐标 | 方向 |
|---|---|---|
| `CD_x1000` | 直接调用 `evaluate_pugaussian_protocol.point_scores`：预测、GT各自按质心和最大半径独立单位球归一化，双向最近邻平方距离均值之和，乘1000 | ↓ |
| `HD_x1000` | 同一旧实现及独立归一化；两个方向最大最近邻平方距离之和，乘1000，`bidirectional_max_squared_sum_v1` | ↓ |
| `P2F_x1000` | 直接调用旧 `p2f_scores`，Open3D无符号点到三角网格距离均值，保存坐标中计算，乘1000 | ↓ |
| `P2M_x1000` | 沿用流体共同尺度：还原OBJ坐标后除以序列首帧网格对角线L，float64精确点到三角网格距离均值，乘1000 | ↓ |
| `MCFE` | 原多尺度绝对平均曲率误差，三个固定半径3h/5h/8h；所有参评网络共同有效锚点，按原值报告 | ↓ |
| `extent_RMSE_percent` | 预测与GT网格X/Y/Z跨度差的RMSE，除以同一L，乘100 | ↓ |
| `thickness_error_percent` | 所有参评网络均恢复双侧的共同探针上，厚度绝对误差除以GT厚度的均值，乘100 | ↓ |
| `bilateral_recovery_percent` | 恢复双侧的探针数除以全部GT合格探针数，乘100；按帧、序列逐级平均 | ↑ |

P2F的GT网格用记录的输入中心、比例变换到预测文件的保存坐标：`(OBJ顶点 - Input中心) / Input比例`。此变换由输入决定，所有网络一致。P2M采用共同序列L坐标，两列保留各自原协议，不能互换。

传统CD不等于此前流体共同L坐标下的CD；旧值在诊断表中保留为 `CD_fixed_L_x1000`。传统HD采用双方最大**平方距离之和**，不混用最大欧氏距离。P2F也不混用共同L归一化后的P2M。

曲率使用独立SCR参考8192点、1024个固定锚点，至少70%的锚点在GT及全部参评网络的三个尺度均有效时才报告该帧MCFE。厚度沿用此前的GT探针与双侧拟合，帧内至少8个GT合格探针才进入厚度汇总。无效值留空，不填零。有效帧、序列和探针数在诊断表中报告。

## 输出

默认目录：`compare/phys-liquid-runs/20261209_fluid_unified_best_v1/`。

```text
run_plan.json                         权重、输入清单、复用来源和待推理网络
prediction_sources.json               八个网络的实际预测目录
status.json                           整体状态
logs/                                 网络与指标日志
metrics_unified_v1/
    summary.csv                       主表：传统三项 + 流体五项
    summary.json
    diagnostics.csv                   有效覆盖、分尺度、轴向误差及辅助指标
    diagnostics.json
    per_frame.csv
    per_sequence.csv
    thickness/per_frame.csv
    thickness/per_sequence.csv
    thickness/summary.csv
    protocol.json                     公式、坐标、模型集合和源码/权重指纹
    status.json
```

## 权重与已有实验限制

统一使用当前训练日志验证值最低的 `best.pth`：RepKPU第90轮、PU-CRN第95轮、Grad-PU第1轮、ANCF-Net第10轮、PointPAD第100轮、PSCU第96轮、PU-DT第391轮、PU-GAT第66轮。

ANCF-Net与Grad-PU仍保留历史选模和原整帧推理设置，局部验证的步长尺度问题会记录在协议中。此入口不按测试结果调整步长或更换权重。MCFE、共同厚度区域随参评集合改变，后续新增模型或换权重时应在新目录重算整组结果。

## 加入训练后的 PUCRN-Fluid

`our/PUCRN-Fluid/train_and_test.py` 会在训练完成后生成新方法预测，并使用以下参数将其加入同一次统一测试：

```bash
python -B compare/phys_liquid/run_unified.py \
  --output compare/phys-liquid-runs/pucrn-fluid-v1/consensus-fps-unified-best-v1 \
  --extra-prediction PUCRN-Fluid=/completed/inference/folder \
  --reuse-run compare/phys-liquid-runs/20261209_fluid_unified_best_v1
```

这里的 `/completed/inference/folder` 是包含该方法 `status.json`、`provenance.json` 和 `predictions` 的目录。加入新方法时要使用新输出目录，九网共同曲率与厚度区域会重新计算。完整训练后自动测试的命令见 `our/PUCRN-Fluid/README.md`。

## 代码验证

CPU指标回归（不启动网络或CUDA）：

```bash
python -B -m unittest discover -s compare/tests -p test_fluid_unified.py -v
```
