# 流体20｜末端精修与历史手工后处理的完整验证

**按完整验证集平均 CD 选中 `t5_gain`。** 在 B 第 50 轮输出上做一次 Half 和 T5，用旧精修头预测的切向增益缩放 T5 位移，再约束整帧净平移和最大半径。该模式无需候选点，也未启用法向投影。相对原 B 三项均值都下降。相对流体 19 的学习精修，曲率出现明确退步，因而保留为可选模式，旧入口和权重均未替换。

## 服务器微调 20 轮

使用服务器上已有的 `compare/phys-liquid-runs/fluid19-v1/fluid/refine/best.pth` 和原始 Phys-Liquid 训练、验证数据。启动时检查精修权重和 B50 的来源，正式训练还会检查数据指纹。优先读取原始 B 缓存。缺失的帧用冻结的 B50 和 GPU 补算，只写入新目录。缓存齐全时精修在 CPU 上运行。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main &&
bash fluid20/start.sh --check-only &&
bash fluid20/start.sh --background --epochs 20 --workers 8 --lr 0.0001
out=compare/phys-liquid-runs/fluid20-v1
tail -f "$out/run.log"
```

预检在临时目录训练 1 批 8 帧并验证 2 帧。正式运行保留 B 第 50 轮和原有 Half、T5、整体保护，继承流体 19 的切向增益，只训练 10 个权重和 1 个偏置。Adam 每批 8 帧，损失为预测和真值分别归一化后的双向平方 CD。MCFE 和尺寸误差仅用于观察，无法保证同步下降。

- `refine/epochs.csv` 记录第 0 轮和新增的 20 轮。第 0 轮为本页下表的 `t5_gain`，只作对照。每轮 MCFE 取与第 0 轮共同有效的测点。
- `refine/selection.json` 记录第 1 至 20 轮中验证集平均 CD 最低的轮次，同分取较早轮次。`improved_cd` 表示该轮是否超过第 0 轮。中断后用同一条正式命令从最近完成的轮次续训。
- `refine/best.pth` 和 `refine/final.pth` 分别是选中轮与末轮。单帧推理可用 `--mode t5_gain --head compare/phys-liquid-runs/fluid20-v1/refine/best.pth`。
- `val/summary.csv` 在全部轮次完成后对比 B、流体 19、微调前、选中轮和末轮，共用五组有效曲率测点。查看 `t5_gain_best` 对 `t5_gain_initial` 的变化即可判断微调收益。默认不读测试集。若需要测试，在正式命令末尾追加 `--test`，选轮完成后才会生成 `test/summary.csv`。

## 微调前的 810 帧验证

| 输出 | CD × 1,000 ↓ | MCFE ↓ | 尺寸 RMSE % ↓ |
|---|---:|---:|---:|
| 原 B | 14.281508 | 0.539597 | 4.907202 |
| 流体 19 学习精修 | 14.283797 | 0.524137 | 4.907200 |
| 旧手工 Half＋T5＋二次曲面 | 14.303185 | 0.527655 | **4.846375** |
| 旧手工版加整体保护 | 14.277196 | 0.527725 | 4.892194 |
| Half＋T5＋整体保护 | 14.275204 | 0.536170 | 4.892190 |
| **同上，启用切向增益** `t5_gain` | **14.274809** | 0.535999 | 4.892167 |
| 局部二次曲面＋两项增益 `half_local` | 14.277562 | 0.523777 | 4.892183 |
| 同上，加跨块校正 `half_cross` | 14.277702 | **0.515768** | 4.889332 |
| 跨块校正＋自适应回缩 `adaptive_cross` | 14.277742 | 0.515855 | 4.884629 |

以上为部分代表性方案。19 组共用 828,792 个有效曲率测点，每帧至少 996 个。前三项均为同一输出的实际得分。按 12 组初试、4 组算子消融、3 组简化版对照依次开展。后两轮参考了先前结果，均为探索性验证。本轮未读取测试集，未重新训练或改变原 B 的选轮。

- **对原 B 的增量。** `t5_gain` 将平均 CD 降低 0.0469%，777/810 帧、9/10 序列改善。MCFE 降低 0.667%，567 帧、10 条序列改善。尺寸均值从 4.907202% 降至 4.892167%，但只有 329 帧改善，2 帧持平、479 帧变差。按序列重采样的尺寸差区间包含零，尺寸收益有限。
- **对原学习精修的取舍。** `t5_gain` 平均 CD 低 0.0629%，但只在 223 帧、3 条序列改善。MCFE 升高 2.26%，805 帧变差。另一组 `half_cross` 对原学习精修的 CD、MCFE、尺寸均值分别降低 0.0427%、1.60%、0.36%，分别改善 528、805、309 帧。它的 CD 高于 `t5_gain` 0.002893，未按 CD 选中。若侧重保留历史曲率收益，可作为单独的补充对照。
- **整体保护的作用。** 在相同的旧手工版上仅加整体保护，CD 从 14.303185 降到 14.277196，尺寸由 4.846375% 升到 4.892194%。保护半径和保护三轴跨度不是等价约束，不能拿旧 Half 的尺寸套用到新输出。
- **样本差异。** 在无整块漏采的 706 帧中，`t5_gain` 相对 B 的 CD 从 0.349714 降至 0.341980，尺寸从 0.327584% 降至 0.289198%。但该子集中的旧学习精修 CD 为 0.340351，低于 `t5_gain`。全部 810 帧始终用于排序。先前未抽到的 760 帧中，`t5_gain` 的 CD 也排第一，仍属同一验证集。
- **复核。** 8 个初试新增分支以双精度最近邻距离独立复算，平均 CD 相对原评分的最大绝对差为 0.000000205。全部 19 组均从逐帧表复核了三项均值。7 项测试覆盖输入点保护、净位移、尺度、候选点对应、手工基线、原增益及推理接口。原头逐点复现使用流体 19 的单线程 CPU 设置。

[19 组完整结果](../tmp/fluid20/manual810/final/summary.csv) · [选优记录](../tmp/fluid20/manual810/final/selection.json) · [逐帧](../tmp/fluid20/manual810/final/by_frame.csv) · [逐序列](../tmp/fluid20/manual810/final/by_sequence.csv) · [配对统计](../tmp/fluid20/manual810/final/paired.csv)

## 精修如何工作

输入是关闭回缩的 B 整帧预测，float32，形状为 (8192, 3)。前 2,048 行是观测点。B 的网络、训练、分块和锚定 FPS 全部保持原样。只对新增的 6,144 点提出位移。

1. **边界。** Half 将超出原始观测包围盒的那一段收回一半。自适应组只收回未被另一点块同方向支持的那一段的一半，没有可靠匹配时回到 Half。所有分支直接从未回缩的 B 开始。
2. **切向。** 复用[五步切向排斥](../weld5c_tune/post.py)，用邻域角度覆盖和法向稳定性限制移动。切向增益为 1 或取自原精修头。
3. **法向。** 复用[24 近邻二次曲面校正](../weld5c_tune/surface_post.py)。若切向有增益，先得到实际切向落点，再在该处算曲面高度。法向增益为 1 或取自原精修头。学习版使用第 20 轮权重的后两行，输入仍取自原始 B。没有重新训练。
4. **可选跨块校正。** 从合并前的候选中取同一局部区域内另一点块的预测，沿用此前跨块实验的单步法向位移。需要按块排列的 24,576 个候选坐标及 FPS 实际选中行号。普通 Half、T5 和局部二次曲面可以独立工作。
5. **整体保护。** 在最末端，将所有提案相对于原始 B 的位移一起处理。冻结原 B 距其中心最远的点。在允许移动的新增点中减去平均位移，撤销会越过原半径的移动，再对剩余点重新计算，直到满足约束。使用 float64 计算中心与半径，最终坐标为 float32。保留关于原 B 中心的最大半径，减少净平移。此操作允许三轴跨度改变，因而不能直接沿用历史 Half 的尺寸分数。CD 仍由原评价函数从最终输出独立归一化后计算。

## 代码和方案名

[独立推理入口](inference.py) · [精修算子](refine.py) · [回归测试](test_refine.py)

| 方案 | 边界及几何校正 | 是否读取原精修权重 | 是否需要候选点 |
|---|---|---|---|
| `manual_safe` | Half＋T5＋二次曲面，两个增益均为 1 | 否 | 否 |
| `no_half` | 去除 Half | 否 | 否 |
| `no_quad` | 去除二次曲面，保留 T5 原边界保护 | 否 | 否 |
| `tangent_gain` / `normal_gain` | 只启用切向或法向学习增益 | 是 | 否 |
| `half_local` / `half_cross` | 固定 Half，两项学习增益，后者加跨块修正 | 是 | 仅后者 |
| `adaptive_local` / `adaptive_cross` | 自适应回缩，两项学习增益，后者加跨块修正 | 是 | 是 |
| `t5_gain` | Half＋T5，只用切向增益，不做二次曲面投影 | 是 | 否 |
| `t5_cross` / `t5_gain_cross` | Half＋T5 后直接用跨块校正，后者启用切向增益 | 仅后者 | 是 |

以上十二个可选模式均含整体保护。诊断表中另有两个旧输出仅加整体保护的对照 `head_safe` 和 `head_cross_safe`，通过 `conserve(raw, old)` 计算。`manual` 是原手工版，未加整体保护。`head20` 是原学习精修，`head20_free` 和 `head20_radius` 是上轮的无锁跨块版及只保护最后一步的版本。原主干和历史精修的默认入口未更改。

## 本机复核

仓库根目录执行，沿用现有的 pufm 环境。推理入口支持原始 B 的单帧 .npy 或含 B 和 ids 的 .npz，只写新文件。使用跨块方案时额外传入同帧的 `--candidates`，对应 .npz 中的 xyz 必须与 ids 和 B 一一对应。

```powershell
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.inference tmp/fluid20/val810/outputs/F0006CL2S1R6_0001.npz tmp/fluid20/manual810/demo_t5_gain.npy --mode t5_gain
```

独立推理不依赖验证标签。批量复核使用[上轮未回缩 B 和全部候选缓存](../tmp/fluid20/val810/README.md)，评分另需本机 810 帧验证数据、上轮的逐测点误差文件和原精修头。

```powershell
& D:/Anaconda/envs/pufm/python.exe -B -m unittest -v fluid20.test_refine
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.proposals
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.validate
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.check_cd
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.summarize
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.ablate
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.summarize --include-ablations
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.validate_simple
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20.summarize --final
```

各组均为本机实际输出。完整 810 帧按 10 条序列等权平均，包含输入缺失独立连通区域的 104 帧。CD 报告双向平方距离均值之和乘 1,000，MCFE 共用 3h、5h、8h 有效测点，尺寸 RMSE 按三轴跨度差相对各序列标定长度计算。每组均保留全部观测点。配对表的差值为后减前，按序列成对有放回抽样 10,000 次，报告平均差的 2.5% 和 97.5% 分位。仅有 10 条序列，结果用于观察变动范围。706 帧、104 帧、前次抽查 50 帧和其余 760 帧均只用于诊断。
