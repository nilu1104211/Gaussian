# Phys-Liquid 三网络训练

适用于 RepKPU、PU-CRN 和 Grad-PU。服务器流体数据根目录为 `/home/zk/fluid_resampling`，仓库根目录为 `/home/zk/Gaussian`。

## 数据和训练协议

正式入口读取已生成的 `/home/zk/fluid_resampling/processed/train_full_boundary_2048_8192_v1` 和 `/home/zk/fluid_resampling/processed/val_full_boundary_2048_8192_v1`。两套生成汇总都需要记录完整采样成功，预期分别为 6247 帧、810 帧。训练、验证、测试序列关系沿用 `/home/zk/fluid_resampling/splits/sequence_80_10_10_seed20261130`。

训练时默认每帧生成 12 个局部 patch，共 74964 个。验证时每帧固定 4 个 patch，共 3240 个。12 个训练 patch 是此次更换数据后的默认制备配置，可通过 `--patches-per-frame` 显式修改，修改后使用新的 `--patch-root`。

patch 中心由整帧 8192 点 GT 上的最远点采样选择，每个中心通过欧氏 KNN 取 1024 点作为监督。新 patch 的 GT 点序固定随机打乱，避免 PU-CRN 的原生非均匀索引抽样意外选择一个距离带。从该 patch 的 GT 中均匀无放回抽取 256 点作为基础 Input。各随机流由集合、序列、帧号和种子确定。三网络使用同一份基础 patch 池。

训练核心直接复用上次 native-full-hdsum-20261127-121840 使用的 PublisherAdapter、PublisherDataset 和 make_config。默认 --native-profile pu1k 对齐此前 PU1K 配置；--native-profile pugan 对齐此前 PU-GAN 配置。默认 PU1K 配置下，RepKPU、Grad-PU 使用固定基础 Input，再按原生方法旋转和缩放。PU-GAN 配置沿用其原生输入采样和抖动设置。PU-CRN 沿用从 1024 点中动态非均匀抽取 256 点及原生旋转增强的行为。各局部 Input 和 GT 共用相应数据读取器的归一化变换。

训练和验证 patch 放在 `/home/zk/fluid_resampling/processed/training_patches_256_1024_v1`，两个 H5 的字段为 `poisson_256`、`poisson_1024` 和 `center_index`，另存 `manifest.json` 记录来源、划分及指纹。每个 patch 独立压缩，读取器逐 patch 读取。这两套点坐标未压缩体积合计约 1.12 GiB，实际大小取决于压缩效果。制备中断后可重复同一入口重建未完成的 patch 缓存，已经完成并通过哈希核验的缓存会复用。

| 方法 | epoch | PU1K 配置 batch | PU-GAN 配置 batch | 模型 seed |
|---|---:|---:|---:|---:|
| RepKPU | 100 | 32 | 32 | 21 |
| PU-CRN | 100 | 64 | 32 | 42 |
| Grad-PU | 60 | 32 | 32 | 21 |

PU-CRN 复用历史实验中的 E0 基线，设置为 stage2=baseline，新增几何损失权重为 0。训练步、损失计算和优化器直接调用历史适配器。RepKPU 与 Grad-PU 也直接调用同一历史适配器的训练步和逐轮调度。Grad-PU 保留原始 ReLU、距离回归和查询点梯度检查。

初始学习率为 0.001。PU-CRN 默认每 50000 次更新乘 0.7，RepKPU 沿用逐轮的原生衰减，Grad-PU 每 20 轮乘 0.5。显式指定 --batch-size 时，PU-CRN 的步数衰减间隔按原训练入口的参考 batch 换算。模型初始化 seed 和训练随机配置沿用历史记录，流体 patch 制备 seed 单独记录为 20261130。

流体数据采用本文件定义的新 patch 制备协议。每轮更新数由新 patch 数和各模型 batch 决定。该点连同新增验证诊断属于更换数据后的实验协议差异。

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
git commit -m "Align fluid baselines with historical native training"
git push origin main
```

## 服务器检查和启动

服务器复用 `scdata-v3` 及 `/home/zk/Gaussian/compare/.pugaussian-runtime/python` 中已有的 CUDA 扩展，入口也识别 `/home/zk/Gaussian/compare/.physliquid-runtime/python`。需要当前训练环境能够加载 `pointops_cuda` 和 `chamfer_3D`。启动队列会读取与旧 GPU 队列相同的训练锁。

```bash
cd /home/zk/Gaussian || exit 1
git pull --ff-only origin main
conda activate scdata-v3 || exit 1
python -B compare/phys_liquid/train.py --data-root /home/zk/fluid_resampling --native-profile pu1k --plan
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
  --native-profile pu1k \
  --run-dir /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v2 \
  > /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v2.launch.log 2>&1 < /dev/null &
echo "PID=$!"
```

查看进度。

```bash
tail -n 40 -f /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v2.launch.log
```

每个网络的日志、状态、权重和 `epochs.csv` 放在实验目录下的模型名子目录。顶层 `completed.json` 记录整组完成状态。短跑结果放在实验目录下的 `smoke` 子目录。

## 中断后继续

使用同一数据、代码、参数、环境和实验目录，加 `--resume`。

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3 || exit 1
nohup python -B -u compare/phys_liquid/train.py \
  --data-root /home/zk/fluid_resampling \
  --native-profile pu1k \
  --run-dir /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v2 \
  --resume \
  >> /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-three-v2.launch.log 2>&1 < /dev/null &
echo "PID=$!"
```

已完成网络会核验并复用权重。未完成的网络从其最后完成的 epoch 恢复，中途未提交的 epoch 重新执行。独立数据制备可用 `--prepare-only`，只跑三个网络短跑可用 `--smoke-only`，单独指定方法可用 `--models RepKPU` 等参数。

权重文件的 `model` 字段是 PyTorch `state_dict`，`model_name` 和 `config` 标明方法及流体实验配置。加载训练结果时使用该字段，并实例化对应原始网络。

## 与历史训练的核对记录

本轮核对了 native-full-hdsum-20261127-121840 保存的三网络 PU1K 和 PU-GAN 配置。epoch、batch、模型 seed、学习率、步数衰减配置和输入策略均按对应原记录生成。

PU-CRN 使用的 E0 网络源码和 Model 计算源码与历史 manifest 的 SHA256 对应，源码中的 Windows CRLF 换行先转换为 LF 后核对。训练代码中的 E0 指此前已运行的 PU-CRN 基线。

回归测试覆盖 patch 数据、划分隔离、缓存指纹、验证统计、两套原生配置，以及训练步和调度直接继承历史适配器。GPU 对照使用相同流体 patch、相同初始化和相同训练随机状态，比较历史适配器与流体入口的 Input/GT、初始权重和单次训练损失。服务器完整训练的收敛和最终性能由正式运行评估。

本次对齐将训练协议版本更新为 v2，新增实验目录使用 fluid-three-v2。旧版入口产生的训练 checkpoint 继续对应旧版代码和配置。

## 新增 ANCF-Net 与 PointPAD

独立入口为 `compare/phys_liquid/train_extra.py`，适配器为 `extra_models.py`。现有三网络 v2 的 Python 源码和续训指纹范围保持原样，新入口使用同一个 GPU 训练锁。默认复用上述 74964 个训练 patch 和 3240 个固定验证 patch，不读取 PU1K/PU-GAN 的旧测试目录。

| 方法 | epoch | batch | seed | 原生目标与调度 |
|---|---:|---:|---:|---|
| ANCF-Net | 100 | 32 | 21 | 距离回归；Adam；每 20 轮学习率乘 0.5 |
| PointPAD | 100 | 32 | 21 | `10 * DCD + regularizer`；Adam 的 deform 参数组学习率为基础值的 0.1；逐轮乘 `0.05 ** (1 / 150)` |

默认 PU1K 参数档位，初始学习率均为 0.001。网络和 Dataset.__getitem__ 直接使用 `n_compare` 中当前提供的源码，输入采样、归一化和增强沿用其原生方式。验证采用序列等权 patch CD，正式比较保存预定最后一轮 `final.pth`，同时保存诊断用 `best.pth` 及完整续训状态 `last.pth`。ANCF-Net 验证沿用原测试代码的 10 次查询点更新，检查有效距离场和查询点梯度。

每个网络独立进程，先完成两者的短跑，再按 ANCF-Net → PointPAD 正式训练。`--wait-for-training` 会等待训练锁释放，期间不制备数据、不启动 GPU 计算；旧队列正常结束或退出释放锁后，新队列才开始。这个选项不修改训练参数，续训时可以继续使用。

本机 PowerShell 上传（仅选择此次新增代码、说明和两个网络；不使用 `git add .`）：

```powershell
cd D:\dkwork\Gaussian
git add -- n_compare compare/phys_liquid/train_extra.py compare/phys_liquid/extra_models.py compare/phys_liquid/TRAINING.md compare/tests/test_phys_liquid_extra_training.py
git diff --cached --stat
git commit -m "Add native fluid training for ANCF-Net and PointPAD"
git push origin main
```

`n_compare/.gitignore` 排除自带的历史输出、权重、数据和编译二进制，保留模型 Python/CUDA 源码及小型 kernel dispositions PLY 文件。不要上传 Windows 编译扩展替代服务器已有算子。

服务器首次启动：

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3 || exit 1
git pull --ff-only origin main || exit 1

python -B compare/phys_liquid/train_extra.py \
  --data-root /home/zk/fluid_resampling --native-profile pu1k --plan || exit 1

mkdir -p /home/zk/Gaussian/compare/phys-liquid-training-runs
nohup python -B -u compare/phys_liquid/train_extra.py \
  --data-root /home/zk/fluid_resampling \
  --native-profile pu1k \
  --run-dir /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-extra-v1 \
  --wait-for-training \
  > /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-extra-v1.launch.log 2>&1 < /dev/null &
echo "PID=$!"
```

该首次启动命令只运行一次；已有任务中断且确认旧进程退出后，在相同命令中增加 `--resume` 并把日志重定向改为 `>>`。保留相同数据、缓存、代码和参数。实验目录中已有训练状态时不能重新无参数覆盖启动。

查看进度：

```bash
tail -n 40 -f /home/zk/Gaussian/compare/phys-liquid-training-runs/fluid-extra-v1.launch.log
```

顶层 `completed.json` 是整组完成标志。`smoke` 子目录成功只表示短跑通过。每个模型正式结果位于 `fluid-extra-v1/ANCF-Net` 和 `fluid-extra-v1/PointPAD`。
