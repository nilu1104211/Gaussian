# 熔池方案 C 补跑对比网络

流体重训主表保留七个对比网络，之后增加了 PUFM。熔池方案 C 已有 PU-CRN、PointPAD、PSCU、PUFM，以及本项目的原 B 和后续消融。本目录默认只补跑另外四个外部网络。

| 网络 | 默认运行 | 批量 | 每轮更新 | 方案 C 适配 |
|---|---|---:|---:|---|
| RepKPU | 是 | 32 | 161 | 置信加权双向根号 CD，保留核正则和两组学习率 |
| Grad-PU | 是 | 32 | 161 | 按查询点最近目标的置信度加权距离回归，固定流体验证实验的推理步长 153 |
| ANCF-Net | 是 | 32 | 161 | 同样按最近目标加权，沿用原推理步长 500 |
| PU-GAT | 是 | 12 | 430 | 根据目标置信度加权软匹配 EMD。仅全置信双目块及相应生成块参与判别器和对抗损失，保留上游调度顺序 |
| PU-DT | 否 | 32 | 161 | 按指派目标的置信度加权粗、精两阶段 EMD。流体主表已移除此方法，单独启用 |

Grad-PU 的多个步长按一个网络计数。PU-Gaussian 不在队列中。原实验不需要重跑。

## 训练、验证与测试

- 只读取原 `weld5c_v1` 数据包，按 `weld5c/checksums.txt` 校验。划分为训练 650 帧、验证 81 帧、测试 82 帧。无需额外轮廓、验证参考包、历史权重或服务器上的 B 结果。
- 从头训练 100 轮。全部使用 `WeldTrain` 的 256→1024 局部块，双目块和拟合面块各半，沿用原旋转、置信度与弱监督策略。采样种子 42，模型初始化沿用流体记录，前三网为 21，PU-GAT 与 PU-DT 为 2021。梯度和损失按各网络检查。
- 每 5 轮对 81 帧做 2048→8192 整帧推理。按原五网规则取平均验证 CD 最低的一轮，平局取较早轮次。每个验证轮次的权重和预测留档，另存第 100 轮。原 B 系列两种选优结果保持不变，合表使用 CD 选优。
- 原始测试面 `test` 和历史回放面 `test_v2` 分开导出，均只用同一组锁定权重。RepKPU 和两种距离回归网络采用普通 FPS，PU-GAT 直接整帧输出，PU-DT 使用成对块推理。没有按测试结果重新选轮。

## 运行

本机只提交本目录，已有上游网络和方案 C 公共代码均已由仓库跟踪。

```powershell
cd D:\dkwork\Gaussian
git add -- weld5c_extra
git commit -m "Add missing Phys-Liquid baselines for weld scheme C" -- weld5c_extra
git push origin main
```

服务器在仓库根目录启动。默认使用原 scdata-v3 环境，若安装位置不同，可设置 `PYTHON_BIN`。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main
bash weld5c_extra/start.sh --background --data /home/zk/weld5c_v1
tail -f compare/phys-liquid-runs/weld5c-extra-v1/queue.log
```

每个网络独立启动进程。先按正式批量做两次更新、恢复状态并验证一帧，通过后才会进入训练。某一网失败会记录 `FAILED` 并继续其余网络，最终打印 `INCOMPLETE`。修复后重跑相同命令，按完整轮次续训并复用已经通过校验的测试预测。成功完成会打印 `DONE`。退出 `tail` 不影响训练。

| 可选参数 | 用途 |
|---|---|
| `--verify-only` | 校验数据和训练源码，不使用 GPU |
| `--check-only` | 只预检，不写正式权重。显存较小时可以加 `--small` 使用批量 2，此时无法检验正式批量的显存需求 |
| `--models Grad-PU ANCF-Net` | 只跑指定网络 |
| `--include-pudt` | 在默认四网之外加入 PU-DT。单跑使用 `--models PU-DT` |
| `--train-only` | 只训练并锁定验证最优，暂不导出测试结果 |
| `--eval-only` | 对已锁定的模型导出并打分 |

优先复用流体实验已有的 CUDA 扩展。前三网使用 `pointops_cuda`、`chamfer_3D`。PU-GAT 需要 `pointnet2._ext`、`emd_cuda`、`knn_cuda`。若服务器已清理原扩展，先确认仍为原 scdata-v3 环境和 PyTorch CUDA 12.1，再在队列结束后按原项目安装脚本恢复依赖。只缺 PU-GAT 时可执行以下命令。

```bash
/home/zk/anaconda3/envs/scdata-v3/bin/python -B compare/phys_liquid/setup_added_networks.py --install --create-toolchain --models PU-GAT
```

## 拉回后合表

服务器独立结果在 `compare/phys-liquid-runs/weld5c-extra-v1/`。默认四网的主集结果为 `summary.csv`、`per_frame.csv` 和 `test_masks.npz`，回放面在 `v2_replay/`。指定子集或启用 PU-DT 时会另建 `subset_*` 目录。模型目录包含 `best.pth`、`final.pth`、`last.pth`、`epochs.csv`、`selection.json` 和预测文件。

将整个 `weld5c-extra-v1` 目录拉回本机同一位置。若只需合表，每个模型只需 `status.json`、`selection.json`、`best.pth`、`test.json` 与 `predictions.npy`。在保留旧五网和 B 消融预测的本机执行以下命令。

```powershell
cd D:\dkwork\Gaussian
D:/Anaconda/envs/pufm/python.exe -B weld5c_extra/compare_extra.py --data data/weld5c_v1 --with-existing
```

默认合表写入 `weld5c-extra-v1/combined/summary.csv`。主集共 12 行，包括八个外部网络、原 B、B_half、B_half_cover、B_half_cover_proj。筛选 `subset=all` 查看 82 帧等权结果。另列 18 帧和 64 帧两个子集。未输入点误差使用参考面中 6144 个未输入点到预测的平均最近邻平方距离乘 1000。MCFE 在 4h、5h、8h 三尺度上重新取所有参评网络共用的有效锚点，每帧少于 717 个时该帧的 MCFE 留空，汇总同时记录有效帧数。新增网络可能改变旧网络的共同锚点及 MCFE。

## 本机测试

```powershell
D:/Anaconda/envs/pufm/python.exe -B -m unittest discover -s weld5c_extra -p "test_*.py" -v
```

单元测试使用 CPU 和部分替代算子，服务器的实际 CUDA 依赖和正式批量仍由队列预检。
