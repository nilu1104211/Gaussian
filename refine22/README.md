# 流体和熔池共用的双向边界精修

流体、熔池使用同一个 [BoundaryHead](head.py)，各自训练一份权重。保持两个 B、锚定 FPS 和第 21 版的全部参数不变。第 0 轮重现各自第 21 版的输出。每帧仅调整靠近六个包围盒面的新增点坐标，保留 2,048 个观测点和内部坐标。

| 数据 | 冻结的 B | 初始精修 | 训练 / 验证 / 测试 | 验证 CD 汇总 | 默认学习率 |
|---|---|---|---|---|---|
| 熔池 | 第 75 轮 | weld21 第 8 轮 | 650 / 81 / 82 | 帧等权 | 0.001 |
| 流体 | 第 50 轮 | fluid21 第 20 轮 | 6,247 / 810 / 732 | 序列等权 | 0.000005 |

## 服务器运行

保留 `compare/phys-liquid-runs/{weld21-v1,fluid21-v1}/refine` 下的 `config.json`、`selection.json`、`best.pth` 和原缓存。程序核对模型来源与数据划分，优先只读复用旧缓存。缺失时需 CUDA 和原 B 权重，补算的候选写入新目录。熔池联合测试需要 `fluid19-v1/weld/test` 的 `protocol.json`、`errors.npz` 和 `per_frame.csv`。流体首次测试需生成 732 帧候选缓存。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash refine22/start.sh --check-only &&
bash refine22/start.sh --background --epochs 20 --workers 8 --test
```

默认使用 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 指定其他解释器。默认查找 `/home/zk/weld5c_v1` 及 `/home/zk/fluid_resampling/processed`，也可指定 `--weld-root` 和 `--fluid-root`。

短测在临时目录对每套数据跑一批 8 帧训练、2 帧验证。正式命令先运行熔池，再运行流体，各微调 20 轮。每个域独立选轮，带 `--test` 时在该域完成选轮与复核后评分。省略 `--test` 只训练和验证。只跑一个域可以追加 `--only weld` 或 `--only fluid`。断点续跑使用同一条正式命令，已跑满的训练会复用，验证汇总和请求的测试会重新生成。修改代码或参数后请另设 `--out`。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/refine22-v1
tail -f "$out/run.log"
```

两套跑完后日志末尾显示 `DONE refine22`。用 Ctrl+C 退出日志跟踪。以下命令从仓库根目录查看结果并打包，跳过原始候选缓存。

```bash
out=compare/phys-liquid-runs/refine22-v1
cat "$out"/{weld,fluid}/refine/selection.json
cat "$out"/{weld,fluid}/{val,test}/summary.csv
tar -czf refine22_results.tar.gz -C "$out" run.log \
  {weld,fluid}/refine/{config.json,epochs.csv,selection.json,best.pth,final.pth,last.pth} \
  {weld,fluid}/{val,test}
```

`B` 为本次使用的原始主干输出，`previous` 为第 21 版，`best` 为选中的第 22 版。熔池测试还汇入第 19 版保存的八个对比网络、旧 B 和旧精修。各表的 MCFE 只在参评方法共同有效的测点上计算。流体测试保存三组分数、共同掩码和预测点云，便于回传后与本机历史对照汇总。

## 结构与训练

1. 以第 21 版的最终位置为基准。原始 B 的点云和同次前向的跨块候选提供局部几何。沿各轴取距离较近的包围盒面，用第 12 邻点距离的中位数估算点间距，边界带宽不超过当前轴跨度的一半。
2. 每轴一个带偏置的线性层，两侧共享系数。每个候选坐标有 12 个输入项，包含常数、与观测边界的相对距离、相对 B 的回缩量、法向分量、点间距、观测距离、粗糙度、异块匹配有效性、匹配距离和高度差、径向权重、异块边界支持率。合计训练 36 个参数。输入只含预测和观测几何。
3. 输出用 tanh 给出有符号的位移比例。正值向外补偿，负值向内回缩，零值保持当前位置。即使某坐标仍在观测边界内，只要落入边界带就可以学习向外移动。位移随离开边界的距离二次衰减。用点到上一版包围球的剩余距离限制三轴联合步长，最远点保持不动。该约束相对于原中心计算，允许整体均值有小幅变化。
4. Adam 每批 8 帧，训练损失沿用双向平方 CD 加 0.5 倍局部切平面误差和 0.002 倍标定跨度 RMSE。流体使用参考网格有效顶点的跨度。熔池使用 [650 帧训练修复面跨度](train_spans.csv)，按原标定长度归一化。标签由 [导出脚本](spans.py) 逐帧校验训练 PLY 摘要和 H5 点位后生成，服务器无需原始 PLY。验证和测试保留原标签。
5. 流体每轮有 781 次更新，熔池每轮 82 次。流体采用保守学习率以减少已有结果的漂移。两个学习率可用 `--fluid-lr` 和 `--weld-lr` 单独设置。仅按第 1 至 20 轮完整验证 CD 最低选优，同分取较早轮。第 0 轮只对照。若全部训练轮的验证 CD 均未优于旧版，`selection.json` 中 `improved_cd` 为 false。保留两版结果，不用测试分数改变选择。

## 单帧推理与检查

输入为已归一化的 (2048, 3) float32 数组，输出为新文件 (8192, 3)。使用原始输入时需要 CUDA 和对应 B 权重。传入带候选的缓存文件时可在 CPU 推理。新精修权重内含冻结的上一版精修参数。

```bash
py=/home/zk/anaconda3/envs/scdata-v3/bin/python
"$py" -B -m refine22.inference weld input.npy weld_result.npy
"$py" -B -m refine22.inference fluid compare/phys-liquid-runs/fluid21-v1/refine/cache/val/00000.npz fluid_result.npy
"$py" -B -m unittest discover -s refine22 -t .
```
