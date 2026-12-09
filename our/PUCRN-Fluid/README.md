# PUCRN-Fluid 流体边界点云上采样

输入为每帧 2048 个观测点，最终输出 8192 点。目标是在尽量降低 CD 的同时，重点降低 MCFE 和三轴尺寸误差。下列命令从仓库根目录运行，使用原来训练 Phys-Liquid PU-CRN 的 Python 环境。

## 训练完成后自动统一测试

服务器拉取代码后执行以下一条训练命令，即可训练主方法 `consensus` 并在完成后自动测试：

```bash
conda activate scdata-v3
cd /home/zk/Gaussian
git pull --ff-only origin main
python -B our/PUCRN-Fluid/train_and_test.py \
  --variant consensus --epochs 100 --batch-size 64 --workers 4
```

流程为同批大小的两批训练检查、正式训练100轮、按验证CD选择 `best.pth`、完整732帧测试。新方法默认固定使用 `fps` 合并，与原PU-CRN结构对照一致。接着复用已核验的八个对比网络预测；缺少的预测会补跑；九个方法统一计算 CD、HD、P2F、P2M、MCFE、尺寸误差、厚度误差和双侧恢复率。CD/HD/P2F直接沿用此前PU-Gaussian统一实现，其他五项沿用流体共同尺度和共同有效区域。

默认训练目录为 `compare/phys-liquid-training-runs/pucrn-fluid-v1/consensus`，九网主表为：

```text
compare/phys-liquid-runs/pucrn-fluid-v1/consensus-fps-unified-best-v1/metrics_unified_v1/summary.csv
```

中断后原命令重跑即可续训或续测。训练已完成时会跳过训练，不重新保存或改变已有best权重。`--print-commands` 只显示将运行的步骤。需要其他合并方式时显式指定 `--merge anchored` 或 `--merge supported`，在验证集确定方式后固定用于测试。变更批大小应使用新训练目录，并保持同组结构对照预算一致。

## 网络改动

主干来自本仓库实际训练 E0 的 [PU-CRN 实现](../PU-GCSNet/network/PUCRN.py)，训练采样使用 [PU-CRN 的原始数据增强](../../baseline/3DVision-main/PointUpsampling/PUCRN/data.py)。[新主干](network/PUCRN.py) 保留第一级扩点和第三级坐标精修，第二级可以切换以下四种结构。训练块依次为 256 → 512 → 1024 → 1024 点。

| `--variant` | 第二级如何生成子点 | 用途 |
|---|---|---|
| `crn` | 特征扩展与坐标残差回归 | 原始结构对照，可严格加载流体 E0 权重 |
| `gaussian` | 在父点切面上生成一对子点，用本地二次曲面修正高度 | 已有高斯结构对照 |
| `mean` | 让近、远两组有效父点曲面估计同一个子点的法向修正，两个组等权合并 | 检验单纯融合邻居的作用 |
| `consensus` | 按几何一致性抑制跨面邻居，由学习门控决定两组邻居的贡献 | 本次提出的结构 |

在 `consensus` 中，每个候选子点先由其父点生成，再查询父点周围最近的 4 个和随后 8 个父点曲面。各邻居在自己的切平面坐标系内计算候选点的高度残差。投影距离、两片曲面的法线夹角、相对于两侧切面的高度偏离共同决定可信度。两组修正量、各组支持强度、两组修正的分歧进入门控网络。只沿源父点法向移动，幅度限制在该父点局部尺度的四分之一内。支持不足时趋近于原生成位置。这两个推理邻域与评价 MCFE 的三个固定半径分别定义。[多邻域曲面修正](network/surface_consensus.py)

整帧推理将 24 个重叠局部块的预测恢复到公共坐标后合并。同一权重在同一帧上的不同合并方案共享同一批候选点。

| 合并模式 | 如何选出 8192 点 |
|---|---|
| `fps` | 沿用原 PU-CRN，对全部候选点做 FPS |
| `anchored` | 保留全部 2048 个观测，按到已选点集的最远距离补 6144 个候选点 |
| `supported` | 在 `anchored` 基础上，为接近或越过观测点六个轴向极值区域的候选点计算支持权重，用“覆盖距离 × 权重”选点 |

`supported` 的权重取决于来自**其他 patch** 的最近预测与当前候选的距离，以及附近观测点对其法向位置的支持。局部平面可信度低时减弱平面项。多个 patch 均支持的轻微外延仍可入选。此策略只在整帧应用，推理输入只包含观测点和网络自己的预测。[整帧合并实现](frame.py)

## 1. 用现有 PU-CRN 权重单独比较合并方式

```bash
cd /home/zk/Gaussian
export FLUID_DATA=/home/zk/fluid_resampling/processed
export E0=compare/phys-liquid-training-runs/fluid-three-v2/PU-CRN/best.pth
export EXP=compare/phys-liquid-training-runs/pucrn-fluid-v1
export EVAL=compare/phys-liquid-runs/pucrn-fluid-v1

python -B our/PUCRN-Fluid/evaluate_fluid.py \
  --data "$FLUID_DATA/val_full_boundary_2048_8192_v1" \
  --case E0 "$E0" fps \
  --case E0_anchored "$E0" anchored \
  --case E0_supported "$E0" supported \
  --output "$EVAL/validation-merge"
```

可另指定 `--limit 10` 和独立的输出目录先检查流转。`--limit` 运行会在协议中记录为子集。相同配置再次运行会复用已完成的帧。

## 2. 只改变网络结构，沿用三级 CD

```bash
python -B our/PUCRN-Fluid/train_fluid.py --variant consensus --smoke \
  --batch-size 2 --output "$EXP/smoke-consensus"

for variant in gaussian mean consensus; do
  python -B our/PUCRN-Fluid/train_fluid.py --variant "$variant" \
    --patches "$FLUID_DATA/training_patches_256_1024_v1" \
    --output "$EXP/$variant" || break
done
```

正式训练默认 100 轮、batch 64、随机种子 42，使用既有的 256/1024 训练与验证 patch 缓存。第一级用 FPS 下采样后的真值，第二、三级用完整 patch 真值，三项 CD 相加。Adam 初始学习率 0.001，衰减沿用 E0 的更新步规则。默认使用历史 E0 的参考 PointNet 算子。显存需要降低 batch 时，为同批结构对照统一设定 `--batch-size`，并将对应的 `crn` 同预算重训作为对照。

每个训练输出目录包含 `best.pth`（验证 patch CD 最低）、`last.pth`（最近完整轮次及优化器状态）和 `epochs.csv`。续训时保留原参数与输出目录，加 `--resume`。MCFE、尺寸误差和整帧选点均不参与这轮反向传播。

## 3. 按三个指标比较结构，再比较合并

```bash
python -B our/PUCRN-Fluid/evaluate_fluid.py \
  --data "$FLUID_DATA/val_full_boundary_2048_8192_v1" \
  --case E0 "$E0" fps \
  --case Gaussian "$EXP/gaussian/best.pth" fps \
  --case Mean "$EXP/mean/best.pth" fps \
  --case Consensus "$EXP/consensus/best.pth" fps \
  --case Consensus_anchored "$EXP/consensus/best.pth" anchored \
  --case Consensus_supported "$EXP/consensus/best.pth" supported \
  --output "$EVAL/validation-structure"
```

`summary.csv` 给出三项越低越好的主指标。`CD_x1000` 是双向平方距离均值之和乘 1000。`MCFE` 在 1024 个固定参考锚点上计算三尺度绝对平均曲率误差，使用所有本次参评方法共同有效的锚点，并记录有效率、有效帧数和三个分尺度读数。`extent_RMSE_percent` 是预测与真值网格的三轴跨度 RMSE，相对首帧网格包围盒对角线归一化后乘 100。先对帧求序列均值，再对序列等权平均。`per_sequence.csv` 和 `per_frame.csv` 可检查收益是否集中在少数序列。比较不同方法时应在同一条命令里传入全部对应 `--case`，使 MCFE 共用同一掩码。[项目指标公式](../../compare/phys-liquid-reports/20261207/Phys-Liquid_点云上采样评价指标计算与公式.md)

先在验证序列确定结构与合并方式，再用同样的 `--case` 组合、`test_full_boundary_2048_8192_v1` 和新的输出目录完成最终测试。特别留意保留观测点对 CD 的影响，当前数据中的输入是 GT 点集的子集。尺寸误差基于原始网格跨度，MCFE 使用另一组独立网格采样作为参考。

## 本地验证

```bash
python -B our/PUCRN-Fluid/test_structure.py -v
```

测试覆盖四个结构的前向和反向、平行双层面上的跨面抑制、观测点保留、加权选点与穷举一致性，以及小型合成训练数据的保存和恢复。只有正式训练权重在相同整帧协议下的结果才能用于判断改进效果。
