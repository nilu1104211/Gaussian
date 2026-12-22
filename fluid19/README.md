# 流体 19 · 熔池重训和两套独立精修

在原服务器仓库 `/home/zk/Gaussian` 中运行。沿用已有的 `scdata-v3` 环境和原仓库的网络代码、CUDA 扩展、`fluid18_refine` 等模块。ZIP 是增量包，只向 `fluid19/` 放文件。服务器如停在更早版本，请先同步到含 `fluid18_refine` 的版本（本次核对的提交为 `ad89dfb`）。

## 一次启动

把 `fluid19_server_v1.zip` 放进服务器仓库根目录，执行下列命令。

```bash
cd /home/zk/Gaussian &&
unzip -o fluid19_server_v1.zip &&
bash fluid19/start.sh --verify-only &&
bash fluid19/start.sh --background
```

通过 Git 同步了 `fluid19/` 代码且服务器已有流体 B 和轮廓文件时，可省去解压。默认解释器为 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用环境变量 `PYTHON_BIN` 指定其他绝对路径。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/fluid19-v1
tail -f "$out/queue.log"
```

按 Ctrl+C 只退出看日志。用 `cat "$out/queue_status.json"` 查看阶段和失败列表。最终日志出现 `DONE queue` 表示训练及测试均完成。出现 `INCOMPLETE` 时检索 `grep -n 'FAILED' "$out/queue.log"`。一个网络失败后继续其他独立任务。熔池 B 失败会跳过熔池精修，某套数据任务不全会暂缓该套汇总。

中断后原样执行 `bash fluid19/start.sh --background`。队列会复查数据和短测，复用已完成的检查点和逐帧缓存，从最后一个完整轮次续跑。同一输出目录有文件锁。代码、训练数据或配置不一致时会拒绝续跑，另开实验可用 `--out`。后台总日志始终写入上面的 `queue.log`。

## 串行顺序

| 顺序 | 数据 | 任务 | 轮数 | 批量 |
|---|---|---|---:|---:|
| 1 | 熔池 | PU-CRN 基线 | 100 | 64 |
| 2 | 熔池 | PointPAD | 100 | 32 |
| 3 | 熔池 | PSCU | 100 | 16 |
| 4 | 熔池 | PUFM（pufm_w_attn） | 100 | 64 |
| 5 | 熔池 | Grad-PU（原版 step 500） | 100 | 32 |
| 6 | 熔池 | ANCF-Net | 100 | 32 |
| 7 | 熔池 | RepKPU | 100 | 32 |
| 8 | 熔池 | PU-GAT（GAN） | 100 | 12 |
| 9 | 熔池 | 新 B | 100 | 64 |
| 10 | 熔池 | 冻结第 9 项最佳 B，新建精修模块 | 20 | 8 |
| 11 | 流体 | 冻结原流体 B 第 50 轮，新建另一套精修模块 | 20 | 8 |

每项单独启动一个 Python 进程。先顺序短测全部任务，主网络各更新两步，精修用 8 帧训练、2 帧验证。短测在临时目录进行。正式训练从头开始或读取本轮断点。全部训练阶段结束后，按熔池、流体的顺序测试。

- 熔池使用 `/home/zk/weld5c_v1` 修复面，650 / 81 / 82 帧。每帧从完整修复面构造 8 个 FPS + KNN 块，共 5,200 块。局部网络按各自加载方式取 256 → 1,024 点，PSCU 和精修使用整帧 2,048 → 8,192 点。去掉外加的强弱点、置信度、间距及高低曲率权重，不混入旧双目块。保留各对比方法原有损失和增强。PU-CRN 使用兼容的 CUDA Chamfer 算子，保留原反向和归约。PU-GAT 和 PSCU 允许已安装的等效 PointNet++ CUDA 接口。
- B 保留原有分阶段 CD、曲率、覆盖和轮廓约束。曲率为有效测点等权 SmoothL1，覆盖项对每块 768 个非输入点等权，轮廓使用二值掩码。曲率和投影分别用 16 和 32 个有效批次重新标定损失系数，保留曲率系数减半、覆盖系数 0.25。B 使用锚定合并，不额外做 Half。
- 流体使用 `/home/zk/fluid_resampling/processed` 的 `{train,val,test}_full_boundary_2048_8192_v1`，6,247 / 810 / 732 帧，序列互斥。流体 B 固定读取 `compare/phys-liquid-runs/fluid10-bcd/B/train/epoch_50.pth` 或同内容的 `test/best.pth`，校验 SHA-256。ZIP 内附流体权重和熔池训练轮廓，原文件缺失时从 `fluid19/assets/` 读取。两个大数据集和已编译环境仍需服务器原有文件。
- 两个精修模块各 55 个可训练参数，从原固定几何处理初始化，只更新精修参数。采用双向等权平方 CD 加三轴跨度 MSE，Adam 学习率 0.001。第 0 轮固定版只作参考。旧精修权重不载入。
- 主网络每 5 轮在完整验证集按 CD 最低选优，精修在第 1 至 20 轮中逐轮选优，平局取较早轮次。测试集只在选优完成后用于推理和打分。预检只核验测试文件清单及校验值。熔池按帧平均，流体先在序列内平均再对 10 个序列平均，MCFE 使用同一组共同有效测点。

## 单项操作和结果

以下为独立可选命令，无需在默认队列后重复执行。

```bash
bash fluid19/start.sh --plan
bash fluid19/start.sh --check-only
bash fluid19/start.sh --background --only weld
bash fluid19/start.sh --background --only fluid
bash fluid19/start.sh --background --eval-only
```

`--verify-only` 核对数据和来源并制备训练块，`--check-only` 只跑短测，`--train-only` 跳过最终测试。可用 `--weld-root`、`--fluid-root` 指定数据根目录。精修及评分默认 8 个 CPU 线程，可设 `--workers`。

```bash
out=compare/phys-liquid-runs/fluid19-v1
cat "$out/weld/test/summary.csv"
cat "$out/fluid/test/summary.csv"
cat "$out"/{weld,fluid}/refine/selection.json
```

熔池表共 10 行模型，流体表是原流体 B 与本次流体精修两行。保留各模型的 `best.pth`、`final.pth`、`last.pth`、`selection.json` 和 `epochs.csv`。回传结果可在服务器仓库根目录打包下列文件。

```bash
(cd compare/phys-liquid-runs/fluid19-v1 &&
 tar -czf ../../../fluid19_results.tar.gz queue.log queue_status.json \
   {weld,fluid}/test/{summary.csv,per_frame.csv,protocol.json,errors.npz} \
   weld/*/{selection.json,epochs.csv,config.json} \
   fluid/refine/{selection.json,epochs.csv,config.json} \
   {weld,fluid}/refine/{best.pth,best_val_frames.csv})
```

本机已有历史流体 8 个对手的逐帧曲率归档。回传并解压至默认结果目录后，在本机仓库根目录执行 `python -m fluid19.join_fluid`，输出 `fluid/test/with_baselines.csv`。也可用 `--test-dir` 指定回传的 `fluid/test` 文件夹。此步骤只用同一套流体数据的历史预测与本次结果重新计算共同测点。
