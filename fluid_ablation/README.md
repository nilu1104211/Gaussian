# 流体四组消融

默认只补训完整高斯结构配三阶段 CD 的一组。熔池和流体一起跑时，按[串行启动说明](../ablation_queue/README.md)操作。旧版 `fluid_ablation_v1.tar.gz` 含早期脚本，已经通过 Git 同步的目录请勿再用它覆盖。

| 结果名 | 模型 | 权重 |
|---|---|---|
| PU-CRN | 原始基线 | 历史 PU-CRN 第 95 轮 |
| B_CD | 完整改进高斯结构，仅三阶段 CD | 从零训练，固定第 50 轮 |
| B | 高斯结构，三阶段 CD 加 L3 曲率损失 | 历史 B 第 50 轮 |
| Refine23 | B 加完整几何精修，包含方向监督 | 内含第 21 版几何头第 20 轮和方向头第 1 轮，均冻结 |

## 只运行流体

```bash
cd /home/zk/Gaussian &&
bash fluid_ablation/start.sh --background &&
tail -n 40 -f compare/phys-liquid-runs/fluid-ablation-v1/run.log
```

- 默认解释器是 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 覆盖。数据根为 `/home/zk/fluid_resampling/processed`，可用 `--processed` 修改。`--workers` 控制 CPU 评分线程数，默认 4。
- 先在独立进程做两批训练和两帧验证的短测，再开始正式训练。只做预检可用 `bash fluid_ablation/start.sh --check-only`。预检不读取测试帧。
- 断点沿用旧名 `train/B_noL3/last.pth`，对应新表中的 `B_CD`。重发启动命令后从上个完整轮次继续，评测每 20 帧保存一次。已有的 `standard/` 和 `matched/` 结果保持原样。
- 根目录 `compare/phys-liquid-runs/fluid-ablation-v1/` 下，`val/` 和 `test/` 各有 `summary.csv`、`per_sequence.csv`、`per_frame.csv` 和 `changes.csv`。当 `status.json` 的 `stage` 为 `completed` 时可取回 `fluid_ablation_results.tar.gz`。逐点误差块留在服务器 `test/blocks/`。
- 独立启动时可选 `--matched-pu`，这会额外训练 PU50 替代历史 PU95，另存四行结果到 `matched-four/`。总队列不传这个选项。

## 服务器上的历史权重

路径均相对仓库根。每个文件都核对 SHA-256。服务器缺失时，可从本地相同路径还原，或按右列文件名放到服务器的 `fluid_ablation/weights/`。这个目录不随 Git 上传。

| 原文件 | 备用文件名 |
|---|---|
| `compare/phys-liquid-training-runs/fluid-three-v2/PU-CRN/best.pth` | `PU95.pth` |
| `compare/phys-liquid-runs/fluid10-bcd/B/train/epoch_50.pth` | `B.pth` |
| `compare/phys-liquid-runs/refine23-v1/fluid/refine/best.pth` | `Refine23.pth` |

B 也可读同一训练目录对应的 `fluid10-bcd/B/test/best.pth` 或 `fluid19/assets/epoch_50.pth`，要求字节一致。完整精修只需要 Refine23 的 `best.pth`。

## 如何解释结果

1. B_CD 用 `build_net("B")`，保留局部曲面生成、邻域共识、双角方向和可学习间距。与 B 核对初始参数、共享源码和训练点块。均无额外成对监督。
2. B 原训练共 100 轮，历史正式选轮为通过 V1 筛选后按验证 MCFE 选第 50 轮，点块验证 CD 最低也在第 50 轮。B_CD 事先固定第 50 轮，种子 42、批量 64、每轮 1,171 步，共 58,550 步。Adam 初始学习率 0.001，沿用原衰减顺序。第 1 轮和每 5 轮记录点块验证 CD。B_CD 与 B 可直接比较同轮次损失变化。PU95 与 B_CD 轮数不同，第一步的差值包含训练预算差异。
3. 全部组从 24,576 个候选中按锚定 FPS 补充 6,144 个新点，保留 2,048 个观测点。统一关闭固定 Half。Refine23 复用 B 的候选及索引。方向头和方向监督均计入几何精修。
4. 分开统计 810 帧验证和 732 帧测试。每帧抽取相同的 1,024 个位置，三个半径和全部四组共同有效才计入 MCFE。每帧至少 717 个有效位置。先对各序列内的帧取均值，再对 10 条序列等权平均。共同测点集合可能与历史表不同。
5. 三项指标越小越好。`changes.csv` 包含三次相邻变化和基线到完整模型的变化。差值为后者减前者，负数表示改善。相对降幅为正表示改善。尺寸误差列单位是百分数，直接相减得到百分点。

## 第 1 轮是否有问题

流体 19、20、21 版各训练 20 轮，均选第 20 轮。Refine23 冻结 B 和第 21 版几何头，仅更新方向分类器。流体每轮处理 6,247 帧，批量为 8，共 781 次更新。20 轮全部完成，验证 CD 在第 1 至 20 轮中最低的轮次是第 1 轮。第 0 轮沿用第 21 版，原程序将它排除在候选外。

| 方向头轮次 | 验证 CD × 1000 ↓ | 验证尺寸 RMSE ↓ | 训练方向交叉熵 ↓ |
|---|---:|---:|---:|
| 0 | 14.26863109 | 4.879001% | — |
| 1 | 14.26863556 | 4.878465% | 1.09697 |
| 10 | 14.26868585 | 4.871324% | 1.01790 |
| 20 | 14.26874164 | 4.862903% | 0.95417 |

从第 0 到第 20 轮，验证 CD 逐轮上升，尺寸误差逐轮下降。第 1 轮相对第 0 轮，10 条验证序列尺寸均改善，9 条的 CD 略升。单看第 1 轮胜出不足以判断过拟合。方向分类在继续学习，优化方向和单一 CD 选轮目标存在取舍。

若以 CD 为首要目标，允许第 0 轮进入候选时会保留第 21 版。保留现有第 1 轮正式结果并列出第 0 轮。后续若要在控制 CD 变化的同时改善尺寸，应在下一次独立实验前约定可容忍的 CD 变化和选轮规则，避免看过测试结果再换轮。

[原始逐轮记录](../compare/phys-liquid-runs/refine23-v1/fluid/refine/epochs.csv) · [原始选轮记录](../compare/phys-liquid-runs/refine23-v1/fluid/refine/selection.json) · [原始验证逐帧表](../compare/phys-liquid-runs/refine23-v1/fluid/val/per_frame.csv) · [原始三组测试表](../compare/phys-liquid-runs/refine23-v1/fluid/test/summary.csv)
