# 流体17 · 熔池方案 C 的 2×2 消融

沿用上次训练的服务器仓库、环境和数据，通过 Git 同步 `weld5c_ablation/`。原训练代码以 `ad266d9` 为准。默认复用两组历史权重，补训两组。历史目录 `compare/phys-liquid-runs/weld5c-v1/` 只读。

| 结果中的名称 | 结构 | 训练损失 | 默认运行方式 |
|---|---|---|---|
| PU-CRN | PU-CRN | 三阶段加权 CD | 复用第 100 轮与验证最优第 25 轮 |
| PU-CRN_L3 | PU-CRN | 三阶段加权 CD + L3 | 从头训练 100 轮 |
| B_noL3 | B | 三阶段加权 CD | 从头训练 100 轮 |
| B | B | 三阶段加权 CD + L3 | 复用第 100 轮与验证最优第 60 轮 |

## 服务器启动

本机推送到 `origin/main` 后，在上次的服务器仓库中拉取并启动。无需上传数据或重新生成点云。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash weld5c_ablation/start.sh --background --data /home/zk/weld5c_v1 &&
tail -f compare/phys-liquid-runs/weld5c-ablation-v1/queue.log
```

脚本优先读取 `/home/zk/weld5c_v1`，默认解释器为 `/home/zk/anaconda3/envs/scdata-v3/bin/python`。可以用 `--data PATH` 指向同一份数据，用环境变量 `PYTHON_BIN` 指定解释器。启动后先检查 16 个数据文件、旧训练代码和四份权重的 SHA-256，再对两个新增组各做两次参数更新和一帧验证。短测通过后顺序训练，最后统一重算四组预测和指标。日志最后出现 `DONE` 表示成功。

按 Ctrl+C 只退出日志查看。中断后在仓库根目录重新执行同一条启动命令即可。按完整轮次续训，训练已经结束时会重新推理并评分。Linux 上同一个输出目录有运行锁。没有必要重复启动。

若只需核对输入或检查显存，可以单独运行下列命令。正式启动已包含这些检查。

```bash
bash weld5c_ablation/start.sh --verify-only
bash weld5c_ablation/start.sh --check-only
```

## 结果怎么看

默认输出目录为 `compare/phys-liquid-runs/weld5c-ablation-v1/`。回传其中的 **`results.zip`** 即可分析。压缩包包含汇总、逐帧得分、曲率掩膜、配置、日志表和权重校验信息。权重留在服务器，新增模型位于 `training/<组名>/`，预测位于相应表格目录下的 `<组名>/predictions.npy`。

| 目录 | 评测面 | 轮次及用途 |
|---|---|---|
| `final/` | 方案 C 稳定修补面 | **主对照**，四组均固定第 100 轮，避免验证合并方式影响选轮 |
| `final/v2_replay/` | 旧版输入与参考 | 同一批第 100 轮权重，检查旧面结果 |
| `best/` | 方案 C 稳定修补面 | 每 5 轮按 81 帧平均验证 CD 最低选取，优先用于同结构的 L3 对照 |
| `best/v2_replay/` | 旧版输入与参考 | 同一批最优权重，检查旧面结果 |

每个目录先看 `summary.csv` 中 `subset=all` 的四行，再看 `effects.csv` 中 `subset=all`、`metric=MCFE` 的对照。正的 `gain_percent` 表示 variant 的误差更小，计算式为 `100 × (1 − variant_mean / baseline_mean)`。`wins` 为逐帧严格胜出的数量。逐帧结果在 `per_frame.csv`，含工况组号和共同有效测点数。

| 对照名称 | 比较内容 |
|---|---|
| L3_on_B | 相对 B_noL3，B 加入曲率损失后怎样变化 |
| L3_on_PU-CRN | 相对 PU-CRN，PU-CRN_L3 加入曲率损失后怎样变化 |
| structure_without_L3 | 两者只用加权 CD，比较 B_noL3 与 PU-CRN |
| structure_with_L3 | 两者均使用 L3，比较 B 与 PU-CRN_L3 |
| full_vs_baseline | 比较完整 B 与原始 PU-CRN 的整体差异 |

## 保持一致的条件

- 使用 `weld5c_v1` 的 650 帧训练、81 帧验证、原划分 82 帧测试。两套测试面对应相同帧号。未使用事后筛选的 case82。先完成训练再测试。
- 沿用方案 C 的原始双目块和修补面块、强弱权重、配对随机旋转、种子 42、批量 64、每轮 80 次更新和学习率计划。局部 256 → 1,024，整帧 2,048 → 8,192。L3 按原方法在各自网络上用训练集梯度标定系数，两组系数可以不同。关闭 L3 时跳过曲率计算。
- 默认模式沿用原验证方式。PU-CRN 两组均用普通 FPS，B 两组均用锚定 FPS。原实验没有保存每 5 轮的全部候选权重，因此无法直接用另一种合并方式重新选出最优轮。固定 100 轮表适合比较结构，最优轮表的跨结构差异包含选轮方式的影响。
- 测试时四组均保留全部 2,048 个输入点，再用锚定 FPS 补 6,144 点，关闭 Half。每张表在历史掩膜和四组预测共同有效的测点上计算 4h、5h、8h 的 MCFE，每帧至少 717 个有效点。合并方式和共同测点可能与旧五网汇总不同。
- 标准 CD、HD 沿用旧口径。附加 `shared_CD_x1000` 用输入坐标统一计算，`unseen_x1000` 衡量 6,144 个未输入参考点到预测的单向覆盖误差。参考面包含估计点。结果为单种子、同一批工况的对照。

## 可选四组重训

如果希望连**验证阶段**也统一保点，或旧权重已经不在服务器上，可单独使用以下模式。它将四组全部从头训练，数据和测试协议不变，另存到带 `-fresh` 后缀的目录。选择一种模式即可。

```bash
cd /home/zk/Gaussian
bash weld5c_ablation/start.sh --background --fresh
tail -f compare/phys-liquid-runs/weld5c-ablation-v1-fresh/queue.log
```
