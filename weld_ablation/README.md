# 熔池四组消融

这次只补训完整高斯结构配三阶段 CD 的一组。实验沿用 Fluid19 的稳定修补面和等权点块。历史 `weld5c-ablation-v1/B_noL3` 使用了加权 CD 和混合点块，单独保留。

| 结果名 | 模型 | 权重 |
|---|---|---|
| PU-CRN | 基线 | Fluid19 熔池第 25 轮 |
| B_CD | 完整改进高斯模块，仅三阶段 CD | 本轮从零训练并选优 |
| B | 高斯模块，三阶段 CD 加联合损失 | Fluid19 熔池第 75 轮 |
| Refine23 | B 加完整几何精修，包含边界方向监督 | 熔池第 21 版第 8 轮与第 23 版第 1 轮，均已冻结 |

B_CD 与 B 共用网络、点块、旋转增强、随机种子 42、Adam 和学习率计划。仅 B 使用等权曲率项、非输入点覆盖项和轮廓投影项，三者合并评价。Refine23 直接加载内部保存的几何头和方向头。程序不重新训练其余三组。

## 服务器运行

在已运行过 Fluid19 和 Refine23 的原仓库中执行。默认解释器是 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 覆盖。默认数据目录是 `/home/zk/weld5c_v1`，可用 `--data` 指定。`--workers` 为 CPU 评分线程数，默认 4。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash weld_ablation/start.sh --background &&
tail -n 30 -f compare/phys-liquid-runs/weld-ablation-v1/run.log
```

命令自动预检，两批更新后保存、重新载入并在两帧验证数据上试算四组结果。预检使用临时目录，退出时清除短测权重。若只做预检，执行 `bash weld_ablation/start.sh --check-only`。正式训练重新初始化。按 Ctrl+C 退出日志跟踪不影响后台进程。意外中断后重复相同的启动命令，训练从最近一个完整轮次继续。

### 原有文件

以下路径均相对 `compare/phys-liquid-runs/`。脚本检查数据和权重摘要，遇到缺失或不匹配的参考权重会停止。

- `fluid19-v1/weld/PU-CRN/best.pth`
- `fluid19-v1/weld/B/best.pth`
- `refine23-v1/weld/refine/best.pth`
- `fluid19-v1/prepared/train.h5` 优先只读复用。若缺失，从冻结的训练修补面重新生成到新目录，再核对点块内容摘要。重建额外占用约 127 MiB。

### 选轮与评测

- 训练集 650 帧，每帧 8 个点块。批量 64，丢弃不足一批的余数，每轮 81 步。训练 100 轮，每 5 轮在全部 81 帧验证集上计算整帧 CD × 1000，取最低者，同值取较早轮次。测试集只在选轮与验证复核完成后使用。
- 各组统一从 24,576 个候选中以锚定 FPS 补充 6,144 点，保留全部 2,048 个输入点，不叠加固定 Half。PU-CRN 原第 25 轮是按普通 FPS 验证选出的，本次使用该权重重新做锚定推理。B 的两个版本按锚定 FPS 验证选轮。此表比较现成基线与各阶段模型，无需将差值解读为等轮次、相同训练实现的严格因果估计。
- 测试集 82 帧、16 个时间组，总表按帧等权。MCFE 取原掩码与四组在三个半径共同有效的位置。每帧至少 717 个测点。共同测点集合改变后，MCFE 可能与历史多网络表有小幅差异。
- 对比第 2、3 行体现联合损失的整体变化。对比第 3、4 行体现完整几何精修的作用。

## 取回结果

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/weld-ablation-v1
cat "$out/status.json"
cat "$out/B_CD/selection.json"
cat "$out/test/summary.csv"
cat "$out/test/changes.csv"
```

当日志显示 `DONE` 且状态为 `completed`，取回 `compare/phys-liquid-runs/weld-ablation-v1/weld_ablation_results.tar.gz`。压缩包包含新增组最佳与末轮权重、配置、选轮和训练记录，以及验证和测试的总表、逐帧表、分组表、变化表、掩码与曲率误差、校验记录。续训用的 `B_CD/last.pth` 留在服务器。`changes.csv` 中 `percent_reduction` 为正表示误差下降。
