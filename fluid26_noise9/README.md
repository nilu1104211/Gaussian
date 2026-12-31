# 流体 26 · 九个对比网络的 4 倍加噪训练

每个网络在流体和熔池上分别从头训练一次，共 18 个独立任务。每个任务只产生一套入选权重，分别在无噪声、1% 和 2% 下测试。队列不读取 Ours 的权重，不启动自研抗噪前端。LiGAPU 排在每个数据集的第九位，和 LGSur-Net 分开训练。

## 使用 Git 同步到服务器

本地和服务器统一使用 `fluid26_noise9/`。本次只需提交这个目录，复用 Gaussian 仓库 `ca598c3` 已有的模型代码、适配器和数据校验清单。训练数据、旧权重、本机编译缓存与 `outputs/` 均无需提交。

在本地仓库根目录提交并推送到 `main`。

```powershell
git add -- fluid26_noise9/
git commit -m "Train nine 4x baselines on fluid and weld with 80/10/10 input noise" -- fluid26_noise9/
git push origin main
```

在服务器的 `main` 分支拉取并检查任务清单。最后应显示 `18 training jobs`。此命令不会删除结果或启动训练。新结果默认写入 `compare/phys-liquid-runs/fluid26-noise9-v1/`。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
unset OUT_DIR &&
bash fluid26_noise9/start.sh --plan
```

## 清理旧流体任务和启动

以下命令仅在旧 LiGAPU 任务已停止、配置和断点相符、训练未完成时删除 `compare/phys-liquid-runs/fluid25-ligapu-4x-v1/fluid/LiGAPU/` 的已知训练产物。旧熔池已完成的结果保持原样。脚本会检查进程锁，发现完成标志、链接或其他文件时保留整个目录。省略 `--apply` 可预览。清理和启动是两个独立操作。

```bash
cd /home/zk/Gaussian
/home/zk/anaconda3/envs/scdata-v3/bin/python -B fluid26_noise9/cleanup_ligapu.py --apply
```

准备正式训练时再执行以下命令。默认会在训练前预检，所有训练结束后用各自的验证集最佳权重测试。不要同时启动旧版八网队列。

```bash
cd /home/zk/Gaussian
unset OUT_DIR
bash fluid26_noise9/start.sh --background
```

只需要训练和验证时，最后一行改用 `bash fluid26_noise9/start.sh --background --train-only`。以后可以单独运行 `--eval-only`。预检、正式训练和评测各自启动新进程，预检不会写入正式权重。默认单卡串行，同一输出目录使用文件锁。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/fluid26-noise9-v1
cat "$out/queue_status.json"
tail -n 60 -f "$out/run.log"
```

按 Ctrl+C 只退出日志。最后的 `DONE` 表示本次选定的任务全部完成。`INCOMPLETE` 时查看 `queue_status.json` 中的 `failed` 及日志中对应的错误。一个任务失败不影响其余独立任务，失败任务不会用其他算子继续。中断后用相同命令重启。队列会重做短测。LiGAPU 每 500 步、验证开始前及轮末保存，可从已保存的批次恢复，验证中断则重做当轮验证。其他模型从最近完整轮次恢复。测试逐帧续算。中途不要改源码、数据、解释器或编译缓存。新实验请先另设 `OUT_DIR`。

## 按需执行

以下命令相互独立。后台参数放在第一位。

```bash
# 仅预检服务器数据、原生算子、参数更新、三档整帧推理及检查点读写
bash fluid26_noise9/start.sh --check-only

# 只需要补跑 LiGAPU 时，以下命令只选中流体和熔池的两个任务
bash fluid26_noise9/start.sh --background --models LiGAPU

# 只跑流体 PU-CRN 和 Grad-PU
bash fluid26_noise9/start.sh --background --only fluid --models PU-CRN Grad-PU

# 单独训练熔池全组
bash fluid26_noise9/start.sh --background --only weld --train-only

# 已经训练并选好权重后，只测试两个原始测试集
bash fluid26_noise9/start.sh --background --eval-only

# 可选，单独复算上一张表的事后筛选熔池 82 帧
bash fluid26_noise9/start.sh --background --display-only
```

仅可选的 `--display-only` 需要额外的 `weld_geometry.npz` 和 `weld_sites.npz`。依次查找 `fluid26_noise9/display82/`、`fluid26_noise8/display82/` 和 `outputs/fluid25_fixed153/`。这两份文件无需随代码提交，正式训练、验证和原始测试均不读取。该展示集基于旧结果筛选，包含原测试集的 55 帧和 27 帧外部案例。展示结果单列为 `display82_summary.csv`，不并入独立测试。服务器无需运行 `--local-cache`，它只允许用于本机小批量预检。

## 环境与数据

- 主解释器默认 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 覆盖。保留原来已配好的 `compare/.physliquid-runtime` 和 `compare/.pugaussian-runtime`。可在启动前设置 `CUDA_VISIBLE_DEVICES=0`。
- PU-CRN 第一次运行会在输出目录 `build/` 中用原作者的两份 `setup.py` 编译 `pointnet2_ops._ext` 和 `losses`。需要 CUDA 版 PyTorch、匹配显卡的 CUDA Toolkit 和 nvcc、兼容的 C++ 编译器、setuptools，以及上游 Python 依赖，包括 matplotlib、plyfile、h5py、tqdm。若 CUDA 不在默认位置，请设置 `CUDA_HOME` 并让 `$CUDA_HOME/bin` 位于 PATH 前部。默认 `MAX_JOBS=2`，编译内存不足可降到 1。启动器不安装依赖。
- LiGAPU 复用之前干净训练的 scdata-v3、PyG、torch_cluster、torch_scatter、torch_sparse 和已有 PointOps。请保留原仓库 `fluid25_ligapu/` 及运行环境中的 `pufm_pointops.so`。旧 PUFM 训练结果不参与本次训练。
- SPU-IMR 使用 `compare/.physliquid-runtime/new_two_networks/venv/bin/python`，并从同一运行目录加载 `_emd_ext/_emd.so`，沿用原来的 timm 和 point-transformer-pytorch。可通过 `SPU_RUNTIME` 和 `SPU_PYTHON` 指定路径。
- 流体 `FLUID_ROOT` 默认在仓库同级 `fluid_resampling/processed`，训练、验证、测试分别为 6,247、810、732 帧。熔池 `WELD_ROOT` 默认在仓库同级 `weld5c_v1`，分别为 650、81、82 帧。预检和训练沿用原始划分，检查帧名、分组互斥、输入与参考的对应关系。临时整理的数据在队列退出时自动清理。
- 预检使用正式批量，抽取至少两批并补齐 10 的倍数。验证只取一帧做完整三档推理。预检 CD 不能当作训练结果。服务器默认批量与历史对比设置一致，实际显存需求以服务器预检为准。

## 训练与评测

每 10 次抽样中随机安排 8 次干净、1 次 1%、1 次 2%，然后重组为模型原来的批量并保留尾批。每轮严格满足比例，单个批次的比例可变。高斯偏移按点、按坐标独立采样，标准差等于干净 2,048 点整帧最大中心半径的对应百分比。重复取到同一帧时重新抽噪声。先加噪，再选邻域和归一化。没有 0.5% 档。

| 网络 | 批量 | 每轮流体 / 熔池样本数 | 训练输入 |
|---|---:|---:|---|
| PU-CRN | 64 | 74,970 / 5,200 | 256 点块 |
| PSCU | 16 | 6,250 / 650 | 2,048 点整帧 |
| PointPAD | 32 | 74,970 / 5,200 | 256 点块 |
| Grad-PU | 32 | 74,970 / 5,200 | 256 点块 |
| ANCF-Net | 32 | 74,970 / 5,200 | 256 点块 |
| RepKPU | 32 | 74,970 / 5,200 | 256 点块 |
| SPU-IMR | 8 | 6,250 / 650 | 2,048 点整帧，自监督 |
| LGSur-Net | 32 | 74,970 / 5,200 | 256 点块 |
| LiGAPU | 20 | 74,970 / 5,200 | 256 点块 |

- 监督训练仅扰动稀疏观测。每个训练块用 256 个输入对应的干净父点和 768 个相邻参考点作为监督，共用输入块的坐标变换。不使用置信权重。原来每帧抽 12 个流体块或 8 个熔池块，流体按整轮向上补至 10 的倍数。
- PU-CRN 使用 `baseline/3DVision-main/PointUpsampling/PUCRN` 中的 CRNet(4)、Model.optimize、三阶段 Chamfer 损失、旋转、Adam、学习率衰减、原生分块推理和 FPS。数据入口按本任务从 2,048 点观测取块，替代原 H5 中从稠密标签重新抽稀的做法，以免抹掉输入噪声。校验 32 个作者源文件及实际加载的扩展。没有 E0、通用 Chamfer 映射或 PyTorch FPS 回退。
- LiGAPU 沿用原适配版 316 通道池化、双流特征、配对旋转及缩放、中点插值和局部几何完整性损失。Adam 初始学习率 0.001，每 20 轮减半。模型内查询扰动保留，和输入观测的 8∶1∶1 加噪分开。推理迭代 10 次，步长 500。流体每轮 3,749 批，尾批 10 个样本，熔池每轮 260 批。两个域均随机初始化，不加载旧的干净训练断点。
- 其余七个网络沿用项目已有适配和各自的优化器、损失及推理流程。SPU-IMR 保留遮挡恢复和三项 EMD，遮挡目标也来自带噪观测，不引入稠密监督。LGSur-Net 仍用稠密点估算法向。Grad-PU 和 ANCF-Net 保留原本的训练查询扰动，整帧推理步长分别为 153 和 500。
- 每项 100 轮，每 5 轮在完整验证集评估三档整帧 CD，按 0.8、0.1、0.1 加权取最低，平分取早轮。测试输入沿用 `Phys23-Noise-v1` 的逐帧种子，跨网络共享噪声，同一帧的 1% 和 2% 共享方向。所有测试使用 2,048 → 8,192，指标为 CD × 1,000、固定 1,024 个参考测点的 MCFE，以及三轴范围 RMSE 百分比。流体先分序列平均，再等权平均 10 条序列。熔池按帧等权。
- 每个任务位于 `runs/<域>/<网络>/`。保留 `config.json`、`epochs.csv`、`last.pth`、`best.pth`、`selection.json`、`frames.csv` 和 `summary.csv`。训练途中 `last.pth` 同时保存当前状态和至今最优权重，完成后才发布 `best.pth`。完整原始测试生成根目录 `summary.csv`，共 54 行。部分队列另存 `selected_summary.csv`。
