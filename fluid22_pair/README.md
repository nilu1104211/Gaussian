# 流体 22 · OUNet 与 SPU-IMR

适用于单卡服务器的原 Phys-Liquid 和熔池 weld5c_v1。只新增 `fluid22_pair/`，沿用两份原仓库的网络代码。先安装过的 `compare/.physliquid-runtime/new_two_networks/venv` 和本机编译的 `new_two_networks/_emd_ext/_emd.so` 必须留在服务器。命令在服务器仓库根目录执行。

## 启动和续跑

v2 把 OUNet 的训练批量从 2 调到 4，SPU-IMR 从 2 调到 8。沿用相同轮数和按轮调整的学习率，每轮参数更新次数随批量增大而减少。首次运行 v2 从第 1 轮开始，旧版的权重、日志和断点留在 `fluid22-pair-v1`，不跨版本续训。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main &&
bash fluid22_pair/start.sh --stop-v1 &&
bash fluid22_pair/start.sh --check-only &&
bash fluid22_pair/start.sh --background
out=compare/phys-liquid-runs/fluid22-pair-v2
tail -n 60 -f "$out/run.log"
```

`--stop-v1` 用于首次切换。它核对工作目录、解释器、模块和旧版队列锁，先停止调度进程，再停止训练或汇总进程，等待旧锁释放。旧版保留上一个完整轮次的断点，未完成的轮次会丢失。单独执行这个选项不会启动训练。

1. 预检读取各划分名册，OUNet 用 8 个训练样本、SPU-IMR 用 16 个训练样本各做 2 次更新，在 1 个验证样本上试跑。预检权重随进程释放，不写入正式断点。未训练好的 OUNet 可能无法生成 8,192 个点。预检会打印原因，正式验证有单独的完整性要求。
2. 正式队列先熔池、后流体，每套按 OUNet、SPU-IMR 的顺序各启一个独立进程。每个网络独立从头训练，选定权重后再测试。每套两网都成功后按共同有效测点汇总。任务失败会记为 failed，后续独立任务仍可进行。低磁盘空间时停止继续派发任务。
3. Ctrl+C 只退出日志查看。查看 `cat "$out/status.json"` 了解任务进度。日志末尾 `DONE fluid22_pair` 表示本次队列全部成功。看到 `INCOMPLETE` 时先查报错。
4. 断线或进程中断后可再次运行 `bash fluid22_pair/start.sh --background`。复用完成的结果和上个完整轮次的训练状态。若只需一套，使用 `bash fluid22_pair/start.sh --background --only weld` 或 `--only fluid`。同一时间只开一个队列。请勿在运行中修改代码、权重或数据。

## 训练与选轮

| 数据 | 服务器目录 | 训练 / 验证 / 测试 | 聚合 |
|---|---|---|---|
| 熔池 | `/home/zk/weld5c_v1` | 650 / 81 / 82 | 帧等权 |
| 流体 | `/home/zk/fluid_resampling/processed` | 6,247 / 810 / 732 | 先按序列平均，再序列等权 |

- 复用 Fluid19 原始整帧。熔池训练使用修复面及原输入索引，验证和测试直接读原 H5。流体读三个 `*_full_boundary_2048_8192_v1` 文件夹，校验样本顺序、输入索引和划分。没有引入额外场景、历史补帧、置信度或流体专用损失。
- 输入 2,048 点，固定评分输出 8,192 点。网络前的坐标变换只从输入求包围盒中心与最大边长，三轴共用一个比例。预测会逆变换回原评测坐标。验证、测试推理接口均不接收参考点云。
- 默认沿用 Fluid19 主网的 100 轮与每 5 轮完整验证。单卡 FP32，OUNet 每批 4 帧，SPU-IMR 每批 8 帧，保留尾批。只按已有 `point_scores` 的双向平方 CD × 1,000 选最低值，同分取较早轮次。两网各用自己的训练损失。任何不能完整验证的轮次都不能入选，未达要求时记录 `epochs.csv` 的 issue。所有轮次都不合格则停止该任务，不测试。
- 每轮原子更新 `last.pth`，包含优化器、学习率状态、历史和最佳验证明细。另存 `best.pth` 的选优权重。检查点写入前给根分区保留 2 GiB，再为临时文件估留空间。训练数据仅在内存中复用，不另写整套数据。

## 两个适配器

**OUNet** 使用原 YAML 的深度 8、网络、增强、分裂分类与位移回归损失，AdamW 初始学习率 0.0005，poly 指数 0.9。训练使用参考树，验证和测试用输入树自由生成。原生输出数量可变，记录首次点数。输出多时做最远点采样，少时用相同输入的固定种子旋转继续推理、逆旋转回原系并去重，达到预算即停，含首轮最多 24 次。显存超限或仍不足时明确报错，不复制点、不用 GT 补点。该操作是为统一输出点数新增的测试时处理，不能把采样后的结果称为原生固定倍率输出。

**SPU-IMR** 使用原自监督掩码恢复、三次 EMD、AdamW 初始学习率 0.001 和余弦调度，预热随轮数缩至 1 轮。训练只用稀疏输入。末批先使 EMD 输入内存连续。沿用上游 EMD 的反向实现，其中没有使用 grad_output，未额外修改梯度或启用混合精度。推理沿用原 8 次生成、30 邻域过滤和最远点采样，距离计算按行分块，将最终目标由 4,096 改为 8,192。若已有 PUFM 的普通 FPS 算子可用就复用，仅调用采样，不加载 PUFM 模型。否则用 PyTorch 实现。

## 查看结果

```bash
out=compare/phys-liquid-runs/fluid22-pair-v2
cat "$out"/{weld,fluid}/summary.csv
cat "$out"/{weld,fluid}/{OUNet,SPU-IMR}/selection.json
```

各网络目录有 `epochs.csv`、`best_val_frames.csv`、`selection.json`、`test_frames.csv`、`test.npy` 和校验记录。`test_frames.csv` 记录首次点数或八轮候选总数、推理次数、合并后采样前点数和 CD。数据集目录有 `per_frame.csv`、`summary.csv`、`errors.npz`、`protocol.json`。MCFE 只在本次两网共同有效的曲率测点上计算，沿用每帧至少 717 个有效点的检查。要与旧网络同表比较，需携带 `errors.npz` 统一测点后重算 MCFE。
