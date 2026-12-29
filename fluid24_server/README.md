# 流体 24 · C3 和原版 PU-CRN 的 8∶1∶1 随机加噪训练

## 在服务器启动

在已有数据与训练权重的服务器使用以下命令。默认在当前可见的第 1 张卡上串行执行。原工程目录为 `/home/zk/Gaussian`，无需复制本机的 B2、B3 训练缓存或 C3 测试结果。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash fluid24_server/start.sh --check-only &&
bash fluid24_server/start.sh --background
```

先检查两套数据、主干及精修权重。每个数据集依次运行 C3、原版 PU-CRN，再配对评分。先熔池，后流体。每次只运行一个模型。预检在临时目录对每个训练阶段执行两步，再取一个验证帧做四档完整推理和计分。预检不读测试帧，不会留下可用于正式实验的权重。预检通过显示 `CHECK OK fluid24_server`。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/fluid24-noise-v1
tail -n 60 -f "$out/run.log"
```

看到 `DONE fluid24_server` 代表正式队列已结束。Ctrl+C 只退出 tail。断线后可重新进入工程目录查看状态，确认进程已退出再重复启动命令。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/fluid24-noise-v1
cat "$out/status.json"
cat "$out"/{weld,fluid}/compare.csv
cat "$out"/{weld,fluid}/audit.json
```

只运行一个数据集可在启动命令末尾加 `--only weld` 或 `--only fluid`。后台参数须放在第一个位置。可通过 `CUDA_VISIBLE_DEVICES` 指定显卡。脚本使用输出目录锁防止同一队列重复运行。C3 从最近的完整验证检查点恢复，PU-CRN 从上个完整轮次恢复，测试按帧续跑。中断后保持代码、环境、轮数和数据路径不变。若要换配置，请在预检及正式运行之前都执行 `export OUT_DIR="$PWD/compare/phys-liquid-runs/fluid24-noise-v2"`，使用新的目录。队列不自动安装软件或替换旧权重。

## 运行依赖

| 项目 | 默认路径 |
|---|---|
| Python，环境变量 PYTHON_BIN | `/home/zk/anaconda3/envs/scdata-v3/bin/python` |
| 流体，FLUID_ROOT | `/home/zk/fluid_resampling/processed`，含 train、val、test 三个 full_boundary_2048_8192_v1 目录 |
| 熔池，WELD_ROOT | `/home/zk/weld5c_v1`，使用原训练集、验证集和 82 帧测试集 |
| 原权重目录，RUNS_ROOT | `compare/phys-liquid-runs` |
| 流体 B50 | `fluid10-bcd/B/train/epoch_50.pth`，也接受对应的 B/test/best.pth 或项目的 fluid19/assets/epoch_50.pth |
| 熔池 B75 | `fluid19-v1/weld/B/best.pth` |
| 两域整帧头 | `refine23-v1/{weld,fluid}/refine/best.pth` |

模型通过 SHA-256、轮次和结构检查。使用项目现有 PyTorch、CUDA、NumPy、h5py、SciPy 和上游依赖。PU-CRN 优先加载已有的 PointNet++ 和 chamfer_3D 扩展，缺失时可使用较慢的 PyTorch 实现。日志及模型配置注明实际采用的算子。不同算子或 GPU 的浮点结果可能有差别。建议至少留 5 GiB 可用磁盘空间，预检以小批量运行，不能保证正式批量的峰值显存。

## 训练与对照

- 训练集整帧顺序循环打乱，每 10 次抽取中随机安排 8 次干净、1 次 1%、1 次 2%。同一帧在不同轮次可获得不同档位和扰动。噪声为每点各坐标独立的高斯偏移，标准差等于干净稀疏帧半径的相应比例。在 2,048 点上先扰动再选邻域，保持 8,192 点稠密真值干净。每个训练块的目标保留 256 个对应的干净父点，补足 768 个相邻点，和输入使用相同的坐标变换。0.5% 只用于测试。
- 服务器使用流体 6,247 / 810 / 732 帧和熔池 650 / 81 / 82 帧，依次为训练、验证、测试。训练与验证的帧及组必须互斥。数据由 [data.py](data.py) 从原有数据重新整理，绝不自动降级使用本机小样本。原先本机的 C3 精修只用了 317 帧流体训练子集。服务器精修开放全部 6,247 帧，结果允许与本机不同。
- [C3](c3.py) 从本域已有 B50 或 B75 及 Refine23 起步。先训练 [输入校正](../fluid24_c3/anchor.py) 7,481 个参数共 1,600 步，再固定它训练块内精修残差 195 个参数共 800 步。每步 10 例，两阶段累计抽样分别为 12,800 / 1,600 / 1,600 和 6,400 / 800 / 800。原网络权重与运行统计保持冻结。校正器按固定验证样本的 XYZ 和法向 RMS 选优，残差按三个档位归一化验证损失的 8∶1∶1 加权和选优。各域分别使用流体 10 帧、熔池 11 帧的固定验证子集。若选中较早的权重，实际参与训练的次数见 `selection.json`。
- [原版 PU-CRN](pucrn.py) 两域均加载仓库 [原作者 CRNet(4)](../baseline/3DVision-main/PointUpsampling/PUCRN/network/PUCRN.py)，从随机初始化训练 100 轮，保留三阶段 CD、同步旋转、Adam、原始学习率及衰减、原生候选点和普通 FPS。统一替换训练数据生成方式。每轮熔池抽取 5,200 例，流体抽取 74,970 例，将 6,247 × 12 向上取为 10 的整倍数。先按 8∶1∶1 生成样本再重组为 64 例一批，保留尾批，所以比例精确到每轮。每 5 轮及末轮按完整验证集的固定块 CD 以 8∶1∶1 加权选优。
- 两套模型的训练历史与选优损失不同。此次比较衡量两种训练方案的最终表现，不能用来单独估计 C3 新增模块的因果贡献。原 PU-CRN 本次两个数据集均走同一上游实现，与旧流体实验的 E0 实现有区别。

## 评测与结果

- [完整测试](evaluate.py) 只在相应模型选择完成后运行。每帧使用与原 Phys23-Noise-v1 相同的确定性扰动，在无噪声、0.5%、1%、2% 下对两模型使用一致的 2,048 点输入，输出 8,192 点。每帧额外用未改动的原网络对干净 C3 输出核对点序和 XYZ。该核验独立于 PU-CRN 比较。
- C3 的 [推理门控](network.py) 只依赖观测。最近邻距离第 1 百分位与中位数之比低于 0.65，且局部平面厚度下四分位达到观测半径的 0.60% 时，两个新增模块才启用。PU-CRN 不接入 C3 校正、锚点约束或 Refine23。
- 两个模型、四档输入共用有效曲率测点，若每帧不足 717 / 1,024 个就只统计该帧 CD 和跨度。流体先对序列内帧求均值，再对序列等权，熔池按帧等权。CD × 10³、曲率 MCFE 和跨度 RMSE (%) 均越低越好。相对降幅为 100 × (1 − C3 / PU-CRN)，正数表示 C3 误差更低。
- `{weld,fluid}/{c3,pucrn}/` 保存配置、训练记录、选中权重 `best.pth`、`selection.json` 和逐帧预测。C3 的 best.pth 仅保存两组新增参数，需要配套原网络权重。`{weld,fluid}/compare.csv` 各含 12 行指标，`frames.csv` 逐帧列出误差和有效测点数，`audit.json` 记录门控触发数、干净输出完全一致帧数和校验码。
- 本机可用 `python -B -m unittest discover -s fluid24_server -t .` 运行单元测试。有本机缓存的 Windows 工作区可使用 `python -Bu -m fluid24_server.run --check-only --local-cache` 做联合短测。正式训练禁止使用该选项。

如需把小体积结果带回本机，可在正式队列完成后从仓库根目录打包。

```bash
out=compare/phys-liquid-runs/fluid24-noise-v1
tar -czf fluid24-noise-v1-results.tar.gz -C "$out" \
  protocol.json status.json run.log \
  {weld,fluid}/{audit.json,compare.csv,frames.csv} \
  {weld,fluid}/{c3,pucrn}/{config.json,best.pth,selection.json} \
  {weld,fluid}/c3/{anchor_history,residual_history}.json \
  {weld,fluid}/pucrn/history.json
```
