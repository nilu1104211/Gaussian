# 流体 20 · Phys-Liquid 最终测试结果

**按全部候选的验证 CD 排名，主结果为 `support_rank`，尺寸 RMSE 为 0.162294%，比 PSCU 低 10.02%。** 另设保留 Half 边界的精修分支，在该约束下按验证 CD 选择 `box_rank_local`，测试表记为 `fluid20_final`。它的尺寸 RMSE 为 0.161152%，比 PSCU 低 10.65%。两套指标各自取自同一份输出点云。

## 732 帧、10 条序列的同表结果

| 方法 | CD × 1,000 ↓ | MCFE ↓ | 尺寸 RMSE % ↓ |
|---|---:|---:|---:|
| PSCU | 0.613860 | 0.455409 | 0.180358 |
| 冻结 B50，本机 | 0.460847 | 0.439035 | 0.184997 |
| 流体 19，服务器 | 0.449777 | 0.426978 | 0.184994 |
| 流体 20 仅切向增益微调 | 0.451390 | 0.435920 | 0.170150 |
| 流体 20 跨块精修 `support_rank` | 0.450656 | **0.424570** | 0.162294 |
| 流体 20 加尺寸约束 `box_rank_local` | **0.448789** | 0.424581 | **0.161152** |

两版均未修改 B50 的网络、分块及采样规则。继续用流体 20 第 20 轮的精修参数，本轮没有重新训练。输入来自同一 732 帧，八个外部网络沿用各自的历史推理输出。所有方法使用 739,205 个共同有效曲率测点，每帧至少 793 个。每条序列先按帧平均，10 条序列再等权平均。尺寸误差以各序列首帧的参考包围盒对角线为尺度，计算预测与参考网格在三轴跨度上的均方根误差百分比。

| 相对 PSCU | CD 相对下降 | MCFE 相对下降 | 尺寸下降（百分点） | 尺寸更好的帧数 | 尺寸更好的序列数 |
|---|---:|---:|---:|---:|---:|
| `support_rank` | 26.59% | 6.77% | 0.018064 | 375 / 732 | 7 / 10 |
| `box_rank_local` | 26.89% | 6.77% | 0.019206 | 356 / 732 | 7 / 10 |

尺寸约束版的尺寸均值优势部分来自少数大误差的下降。按序列做 10,000 次配对重采样，与 PSCU 尺寸之差的 2.5% 至 97.5% 分位范围为 −0.045105 至 +0.004057 个百分点。样本只有 10 条序列，不能推断每帧都改善。约束版的 MCFE 比 `support_rank` 高 0.000011。相对流体 19，约束版三项均值都降低，`support_rank` 的测试 CD 则高约 0.20%。

## 选优范围与尺寸来源

全部方案中 `support_rank` 的验证 CD × 1,000 为 14.271236，低于约束版的 14.274847。将前者保留为原选优规则下的主结果。尺寸约束版供对照，四个候选都保留原 B 超出输入包围盒部分的一半，使用 810 帧完整验证 CD 决定内部精修方式。约束版验证尺寸均值为 4.846375%，`support_rank` 为 4.884884%。两版均在本次测试评分前锁定。

约束版复用 `support_rank`，依据未精修 B 的 Half 计算六个边界，把输出限制到对应范围，必要时由距离边界最近的生成点补足对应极值。原始最远点若需要回缩，可在边界平面内尝试保留原半径。只有移动不超过一个估计点距且仍在盒内才接受。2,048 个原始观测点始终固定，尺寸由几何边界约束决定。Half 的参数来自历史实验，历史测试数据曾用于比较后处理。本次结果是同一基准上的复核，不能视为首次在全新测试集上盲测。

## 文件与复现

- [总表](../tmp/fluid20/cross_test732/selected/with_baselines.csv) · [逐序列](../tmp/fluid20/cross_test732/selected/by_sequence.csv) · [逐帧](../tmp/fluid20/cross_test732/selected/joined_frames.csv) · [成对统计](../tmp/fluid20/cross_test732/selected/paired.csv)
- [主结果点云](../tmp/fluid20/cross_test732/selected/support_rank.npy) · [约束版点云](../tmp/fluid20/cross_test732/selected/fluid20_final.npy) · [帧号索引](../tmp/fluid20/cross_test732/selected/frames.csv)。两份数组均为 float32，形状 (732, 8192, 3)，坐标系为对应帧的归一化输入坐标。
- [原选优记录](../tmp/fluid20/cross810/all/selection.json) · [边界约束选优记录](../tmp/fluid20/cross810/size/selection.json) · [验证对照](../tmp/fluid20/cross810/size/summary.csv) · [约束版独立复算](../tmp/fluid20/cross_test732/selected/verification.json)

本机仓库根目录执行。单帧输入为归一化 float32、形状 (2048, 3) 的观测点。两个分支均可独立运行，无需在运行时读取验证或测试真值。

```powershell
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20_cross.inference input.npy support_rank.npy
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20_cross.final input.npy box_rank_local.npy
```

完整复核使用本机验证缓存、历史八网与流体 19 的测试存档和 B50、流体 20 精修头权重。原始帧推理使用 CUDA。合表脚本复核来源和共同测点，不改变历史文件。

```powershell
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20_cross.select_size --workers 10
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20_cross.cache_test
& D:/Anaconda/envs/pufm/python.exe -B -m fluid20_cross.evaluate_final --workers 11
& D:/Anaconda/envs/pufm/python.exe -B -m unittest fluid20_cross.test_boundary fluid20_cross.test_refine fluid20.test_refine
```
