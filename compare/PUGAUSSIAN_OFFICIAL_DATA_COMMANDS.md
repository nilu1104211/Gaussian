# PU-Gaussian：直接运行官方数据生成脚本

日期：2026-12-01。

数据生成后直接使用官方顶层训练循环重跑两套数据集，参见 [完整重跑命令](D:/dkwork/Gaussian/compare/PUGAUSSIAN_OFFICIAL_RERUN_COMMANDS.md)。该完整入口包含按作者说明补齐的阶段采样 20→6，以及用户要求的验证 CD 最优 best / 最后一轮 final 分别保存和统一测试。

这条入口用于替代此前自建的 Gaussian 数据生成实现。它在子进程中直接执行仓库内的三份官方脚本，不改写 Poisson、XYZ 精度、FPS、KNN、patch 数、点序或 H5 写法：

1. `compare/PU-Gaussian-main/prepare_pugan.py`
2. `compare/PU-Gaussian-main/prepare_pu1k.py`
3. `compare/PU-Gaussian-main/generate_dataset.py`

执行顺序为 PU-GAN 表面点云、PU-GAN 多密度 H5、PU1K 表面点云、PU1K 多密度 H5。PU1K 生成器直接追加本条流程生成的 PU-GAN H5。

## 本次改动的范围

新增入口 `compare/prepare_pugaussian_official_data.py` 只负责路径、子进程调度、日志、完整性检查和继续未完成的数据生成。它没有修改三份官方脚本，没有启动模型训练或 benchmark 测试。

旧 native 训练入口仍然存在。要使用新生成的数据，必须显式给后续实验传入这两个新 H5；只生成新数据不会自动改变旧训练结果，也不会将旧 worker 的增强和划分行为改成官方顶层训练循环。

## 服务器上执行

先将新增脚本和本文同步到服务器，然后在 Linux 环境中执行：

```bash
cd ~/Gaussian
conda activate scdata-v3
python compare/prepare_pugaussian_official_data.py --output-root data/pugaussian_official_20261201 --plan
```

`--plan` 只打印四个阶段的官方命令，不创建数据，不加载 CUDA。检查输出路径后，生成两套数据：

```bash
python -u compare/prepare_pugaussian_official_data.py --output-root data/pugaussian_official_20261201
```

仅准备 PU-GAN：

```bash
python -u compare/prepare_pugaussian_official_data.py --output-root data/pugaussian_official_pugan_20261201 --datasets pugan
```

指定 `--datasets pu1k` 时，也会先生成 PU-GAN，因为作者的 PU1K 生成器需要追加它。

该入口沿用 `scdata-v3` 和 `.pugaussian-runtime` 的依赖 / CUDA 检查，并使用现有训练锁，防止与 GPU 队列同时执行。数据读取位置默认 `~/Gaussian/data`，可用 `--data-root` 指定另一目录。

## 文件输出与原始数据保护

默认完整流程输出如下：

```text
data/pugaussian_official_20261201/
  official_data_manifest.json
  pugan_surface.log
  pugan_patches.log
  pu1k_surface.log
  pu1k_patches.log
  PU-GAN/
    simple -> 原始 simple 目录
    complex -> 原始 complex 目录
    medium -> 原始 medium 目录
    train_pointcloud/input_2048_20X/
      input_2048/*.xyz
      gt_40960/*.xyz
    train/pugan_x20.h5
  PU1K/
    train_pointcloud/input_2048_20X/
      input_2048/*.xyz
      gt_40960/*.xyz
    train/pu1k_x20.h5
```

官方 `prepare_pugan.py` 的 `--save_dir` 会被脚本内部覆盖，它实际在 `--dataset_dir` 下写入 `train_pointcloud`。入口因此为它准备单独的工作目录，仅把原始 `simple/complex/medium` 目录链接进来；官方脚本生成的文件写到新的工作目录。

PU1K 预处理使用原始 raw mesh 目录作为输入，显式指定新的 `--save_dir`。入口不会写入旧 native H5、已保存的权重或旧实验目录，也不会重新划分测试数据。

本入口严格按官方目录布局读取 PU-GAN 的 `simple/complex/medium`，不把 `train` 目录中的 mesh 自动搬移或重新分组。预检要求 PU-GAN 共 120 个、PU1K 共 900 个 mesh，且各数据集内文件名唯一，避免官方 XYZ 输出被同名文件覆盖。

## 校验与生成记录

- 记录三份官方脚本及全部输入 mesh 的 SHA256。
- 保留官方中间 XYZ，包括脚本原有 `%.6f` 保存精度。
- 检查 XYZ 点数、有限值和物体名称。
- 检查 H5 的四组字段、float32 类型、有限值及 patch 数。
- PU-GAN H5：24000 个 patch；PU1K H5：69000 个 patch。
- 每个 H5 包含 `poisson_256`、`poisson_1024`、`poisson_1536`、`poisson_5120`。
- 记录各阶段输出文件的 SHA256，成功阶段才写入 `completed`。

随机采样沿用官方脚本的行为：本入口不注入 seed、不重排官方 `glob` 顺序。因此不声称能重新生成作者发布权重训练时逐点相同的数据；完成后应保留并复用这次有指纹记录的 XYZ / H5。

官方 `generate_dataset.py` 会累计 GPU 张量再拼接、写 H5。本入口保留该行为，不再用此前自建的分块生成器替代；当前本机检查不构成完整服务器生成成功的证明。

## 中断后继续生成

```bash
python -u compare/prepare_pugaussian_official_data.py --output-root data/pugaussian_official_20261201 --resume
```

继续时必须使用相同输入、输出路径和 `--datasets`。已完成阶段校验输出 SHA256 后跳过；未完成的阶段从该官方脚本开头重新执行，可能覆盖该阶段在新目录内留下的不完整输出。它不支持恢复官方生成器内部某个 mesh / batch 的内存状态。

不加 `--resume` 时，入口拒绝使用任何已经存在的输出根目录。源码、输入或已完成输出变化时，继续生成会报错。

日志示例：

```bash
tail -n 40 data/pugaussian_official_20261201/pugan_surface.log
tail -n 40 data/pugaussian_official_20261201/pugan_patches.log
```

## 后续训练的数据参数

新 H5 可以通过已有入口支持的两个参数显式传入：

```text
--gaussian-pugan-h5 data/pugaussian_official_20261201/PU-GAN/train/pugan_x20.h5
--gaussian-pu1k-h5 data/pugaussian_official_20261201/PU1K/train/pu1k_x20.h5
```

更换数据对应新的实验，不在旧运行上恢复训练。后续仍需明确采用“官方顶层训练循环”还是“现有 native worker”；两者的数据增强执行时机和 90% / 全量训练划分差异，不会被这次数据入口改动自动解决。

## 本机检查范围

标准库测试检查官方命令路径、阶段顺序、PU1K 追加来源、PU-GAN 输出隔离、同名文件保护、原始输入路径保护和已有输出拒绝覆盖。`--plan` 可在没有 CUDA 或训练数据的本机运行。完整的官方 XYZ / H5 生成需要服务器依赖、原始 mesh 和 GPU，本次没有在本机执行完整生成。
