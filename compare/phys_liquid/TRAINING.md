# Phys-Liquid 三网络训练

适用于 RepKPU、PU-CRN 和 Grad-PU。服务器流体数据根目录为 `/home/zk/fluid_resampling`，仓库根目录为 `/home/zk/Gaussian`。

## 数据和训练协议

正式入口读取已生成的 `/home/zk/fluid_resampling/processed/train_full_boundary_2048_8192_v1` 和 `/home/zk/fluid_resampling/processed/val_full_boundary_2048_8192_v1`。两套生成汇总都需要记录完整采样成功，预期分别为 6247 帧、810 帧。训练、验证、测试序列关系沿用 `/home/zk/fluid_resampling/splits/sequence_80_10_10_seed20261130`。

训练时默认每帧生成 12 个局部 patch，共 74964 个。验证时每帧固定 4 个 patch，共 3240 个。12 个训练 patch 是此次更换数据后的默认制备配置，可通过 `--patches-per-frame` 显式修改，修改后使用新的 `--patch-root`。

patch 中心由整帧 8192 点 GT 上的最远点采样选择，每个中心通过欧氏 KNN 取 1024 点作为监督。新 patch 的 GT 点序固定随机打乱，避免 PU-CRN 的原生非均匀索引抽样意外选择一个距离带。从该 patch 的 GT 中均匀无放回抽取 256 点作为基础 Input。各随机流由集合、序列、帧号和种子确定。三网络使用同一份基础 patch 池。

训练数据读取继续调用各方法的原生增强和采样逻辑，使用此前 PU1K 参数配置。RepKPU、Grad-PU 默认使用固定基础 Input，再按原生方法旋转和缩放。PU-CRN 沿用从 1024 点中动态非均匀抽取 256 点及原生旋转增强的行为。各局部 Input 和 GT 共用相应数据读取器的归一化变换。

训练和验证 patch 放在 `/home/zk/fluid_resampling/processed/training_patches_256_1024_v1`，两个 H5 的字段为 `poisson_256`、`poisson_1024` 和 `center_index`，另存 `manifest.json` 记录来源、划分及指纹。每个 patch 独立压缩，读取器逐 patch 读取。这两套点坐标未压缩体积合计约 1.12 GiB，实际大小取决于压缩效果。制备中断后可重复同一入口重建未完成的 patch 缓存，已经完成并通过哈希核验的缓存会复用。

| 方法 | 默认 epoch | 默认 batch | 模型 seed | 损失与优化 |
|---|---:|---:|---:|---|
| RepKPU | 100 | 32 | 21 | 原生 CD、核点正则、Adam 参数分组及逐轮调度 |
| PU-CRN | 100 | 32 | 42 | 原始 CRNet、三阶段 CD 之和、Adam 及步数衰减 |
| Grad-PU | 60 | 32 | 21 | 原生距离回归、Adam 和每 20 轮乘 0.5 的调度 |

PU-CRN 的每阶段 CD 沿用原公式 `0.5 * mean(pred_to_gt) + 0.5 * mean(gt_to_pred)`。原始网络的 FPS、分组和距离运算复用已安装的 CUDA 扩展。若环境有 PointNet++ 扩展则直接使用，否则使用已有 pointops CUDA 的对应操作。每个 worker 运行距离值、梯度及 PU-CRN 分组/FPS 的参考核对。

PU-CRN 的衰减间隔沿用原 PU1K 配置按 batch 换算，batch=32 时为 100000 次更新。正式日志记录每轮更新数和学习率。`--epochs` 与 `--batch-size` 可以显式覆盖预算，新的配置写入实验记录。

## 验证和权重

默认第 1 轮、每 5 轮和最后一轮计算固定验证 patch 的双向平均平方 CD 之和，可用 `--val-every` 修改间隔。先对每帧 patch 平均，再对每条序列的帧平均，最后按序列等权平均。该字段名为 `val_patch_CD_sq`，对应局部归一化坐标中的验证诊断值。Grad-PU 沿用官方查询点更新方法，按样本调用其推理函数。整帧流体 CD、曲率、厚度等指标仍需后续整帧预测和相应评价入口计算。

正式比较继续使用预定最后一轮的 `final.pth`。同时保存验证 patch CD 最低的 `best.pth` 供诊断，`last.pth` 包含模型、优化器、调度器、随机状态和历史，可从最后完成的 epoch 续训。每个模型保留这三个文件，逐轮记录写入 CSV/JSONL。

三个网络各在独立进程中运行，先对全部选定网络完成短跑检查，再依次正式训练。Grad-PU 检查距离场正值和查询点梯度，训练过程检查参数梯度与有效更新。学习目标使用各自原生损失。

## 上传 Git

本机 PowerShell 执行以下命令提交本次入口、说明和回归测试。

```powershell
cd D:\dkwork\Gaussian
git add -- .gitignore baseline/3DVision-main/PointUpsampling/PUCRN/data.py compare/phys_liquid/training_data.py compare/phys_liquid/training_model.py compare/phys_liquid/train.py compare/phys_liquid/TRAINING.md compare/tests/test_phys_liquid_training.py
git diff --cached --stat
git commit -m "Add Phys-Liquid native training for three baselines"
git push origin main
```

## 服务器检查和启动

服务器复用 `scdata-v3` 及 `/home/zk/Gaussian/compare/.pugaussian-runtime/python` 中已有的 CUDA 扩展，入口也识别 `/home/zk/Gaussian/compare/.physliquid-runtime/python`。需要当前训练环境能够加载 `pointops_cuda` 和 `chamfer_3D`。启动队列会读取与旧 GPU 队列相同的训练锁。

```bash
cd /home/zk/Gaussian || exit 1
git pull --ff-only origin main
conda activate scdata-v3 || exit 1
python -B compare/phys_liquid/train.py --data-root /home/zk/fluid_resampling --plan
df -h /home/zk/fluid_resampling /home/zk/Gaussian
```

预期打印 74964 个训练 patch、3240 个验证 patch，以及三个方法的预算。

以下后台命令包含 patch 制备、三个网络短跑和正式训练。使用一个新的实验目录。

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3 || exit 1
mkdir -p /home/zk/Gaussian/compare/phys-liquid-training-runs
nohup python -B -u compare/phys_liquid/train.py \
  --data-root /home/zk/fluid_resampling \
  --run-dir /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v1 \
  > /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v1.launch.log 2>&1 < /dev/null &
echo "PID=$!"
```

查看进度。

```bash
tail -n 40 -f /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v1.launch.log
```

每个网络的日志、状态、权重和 `epochs.csv` 放在实验目录下的模型名子目录。顶层 `completed.json` 记录整组完成状态。短跑结果放在实验目录下的 `smoke` 子目录。

## 中断后继续

使用同一数据、代码、参数、环境和实验目录，加 `--resume`。

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3 || exit 1
nohup python -B -u compare/phys_liquid/train.py \
  --data-root /home/zk/fluid_resampling \
  --run-dir /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v1 \
  --resume \
  >> /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v1.launch.log 2>&1 < /dev/null &
echo "PID=$!"
```

已完成网络会核验并复用权重。未完成的网络从其最后完成的 epoch 恢复，中途未提交的 epoch 重新执行。独立数据制备可用 `--prepare-only`，只跑三个网络短跑可用 `--smoke-only`，单独指定方法可用 `--models RepKPU` 等参数。

权重文件的 `model` 字段是 PyTorch `state_dict`，`model_name` 和 `config` 标明方法及流体实验配置。加载训练结果时使用该字段，并实例化对应原始网络。

## 本机核验记录

2026-12-02 在本机完成以下核验。

- 5 项回归测试通过，覆盖 Input 子集、确定性 patch、序列隔离、诊断样本限制、源数据变化检测、压缩缓存复用、验证序列等权和原生训练预算。
- 用 4 个真实帧（训练 2 帧、验证 2 帧）构建诊断数据，覆盖 batch=32 的三个模型短跑和两轮训练。该测试将每训练帧 patch 数设为 32，以得到 64 个训练 patch。三个模型均完成反传、有效参数更新及验证，输出带有 `diagnostic=true` 标记。
- 模拟 RepKPU 第 1 轮 checkpoint 提交后中断，再恢复完成第 2 轮，核对了优化器、调度器、随机状态和累计更新数。
- 模拟缺少 PointNet++ 扩展的环境，PU-CRN 使用既有 pointops CUDA 完成前向、反传及验证，距离值、梯度、FPS、分组和分组梯度核对通过。

服务器完整数据预算训练的收敛和最终性能，由正式运行结果评估。
