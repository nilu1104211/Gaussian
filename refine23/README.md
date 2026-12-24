# Refine23 有方向监督的边界精修

[结构](head.py) · [标签来源](labels.py) · [训练目标](loss.py) · [训练和选优](train.py) · [方向统计](audit.py)

流体和熔池共用一个六面分类器的实现，分别训练和保存权重。冻结 B、锚定 FPS 与各自第 21 版按验证 CD 选出的几何精修。复用 `refine22` 的边界特征、缓存读取和评估代码，无需训练第 22 版或加载其权重。

| 数据 | B | 起点 | 训练 / 验证 / 测试帧 | 每轮更新 | 学习率 | 指标汇总 |
|---|---|---|---|---|---|---|
| 熔池 | 第 75 轮 | weld21 第 8 轮 | 650 / 81 / 82 | 82 | 0.003 | 帧等权 |
| 流体 | 第 50 轮 | fluid21 第 20 轮 | 6247 / 810 / 732 | 781 | 0.000005 | 序列等权 |

## 运行

本机在仓库根目录仅提交两个模块。其他已有改动不在本次提交范围内。

```powershell
Set-Location D:\dkwork\Gaussian
git add -- refine22 refine23
git diff --cached --check -- refine22 refine23
git commit -m "Refine23: supervise six boundary directions with frozen B" -- refine22 refine23
git push origin main
```

服务器上保留 `compare/phys-liquid-runs/{weld21-v1,fluid21-v1}/refine` 下的 `best.pth`、`config.json`、`selection.json` 和原候选缓存。程序按帧检查并只读复用缓存。缺失时会调用对应的 B 和 CUDA，写到新目录。熔池联合测试依赖 `compare/phys-liquid-runs/fluid19-v1/weld/test` 的 `protocol.json`、`errors.npz` 和 `per_frame.csv`。流体测试首次运行可能需要重算 732 帧候选。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash refine23/start.sh --check-only &&
bash refine23/start.sh --background --epochs 20 --workers 8 --test
```

短测在临时目录各取 8 帧训练、2 帧验证。正式命令依次运行熔池和流体，各微调 20 轮。每个数据集独立选轮，核对验证分数后再执行该数据集的测试。仅训练和验证可省略 `--test`。追加 `--only weld` 或 `--only fluid` 可只跑一套。中断后重复正式命令，从最近完整轮次恢复。修改训练配置或代码后另设 `--out`。默认解释器为 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 指定。可用 `--weld-root` 和 `--fluid-root` 指定数据目录。

```bash
out=compare/phys-liquid-runs/refine23-v1
tail -f "$out/run.log"
```

日志末尾看到 `DONE refine23` 后按 Ctrl+C 退出跟踪。在仓库根目录查看并打包结果，跳过候选缓存。

```bash
out=compare/phys-liquid-runs/refine23-v1
cat "$out"/{weld,fluid}/refine/selection.json
cat "$out"/{weld,fluid}/{val,test}/summary.csv
cat "$out"/{weld,fluid}/test/direction_summary.json
tar -czf refine23_results.tar.gz -C "$out" run.log \
  {weld,fluid}/refine/{config.json,directions_train.json,epochs.csv,selection.json,best.pth,final.pth,last.pth} \
  {weld,fluid}/{val,test}
```

## 方向如何学习

1. 以第 21 版预测的 X、Y、Z 轴最小面和最大面为基准。设局部点间距为 h，取原始 B 新增点到第 12 近邻的距离中位数乘以 √(π/12)。对最小面计算“预测下界 − 参考下界”，对最大面计算“参考上界 − 预测上界”。正值表示需要向外补偿，负值表示需要回缩。绝对差不超过 0.1h 的训练标签为保持。0.1 是容差超参数，推理时无需参考面。
2. 训练时，熔池读取 [650 帧完整修复面的六个边界](train_bounds.csv)，流体读取各参考网格中被三角面使用的顶点。两者都按观测输入的中心与尺度转换。没有可移动坐标的面忽略方向损失。只用训练集统计特征均值、标准差和各类数量。按类频数的平方根倒数加权，平均权重归一到 1。
3. 汇聚边界邻域的局部法向、点间距、粗糙度、异块匹配支持等信息，并加入观测和 B 的边界差、极值点间隔、密度、可移动幅度、轴和正负侧，得到每面 22 维特征。六个面共享一个 22→3 线性分类器，共 69 个可训练参数。前一版的参数全部冻结。
4. 方向为得分最高的动作。保持或最高分并列时位移为零。回缩或补偿时，用第一和第二名的 softmax 概率差控制位移比例。距边界越远，位移按二次函数衰减。单轴边界带宽至多为 h 或该轴半跨度中的较小值。联合位移受旧包围球剩余空间限制，2,048 个观测点和边界带外的坐标不动。某一侧的回缩可能被固定观测点挡住，实际跨度还受对侧影响。
5. 分类器权重和偏置从零开始，第 0 轮复现原结果。训练损失为双向平方 CD + 0.5 × 置信度加权切平面误差 + 0.002 × 标定跨度 RMSE + 0.00001 × 加权方向交叉熵。Adam 每批 8 帧。流体每轮更新次数多，采用较小学习率限制已有结果的漂移。

## 如何判断效果

- `refine/selection.json` 只按第 1 至 20 轮完整验证集 CD 最小选优，同分取较早轮。第 0 轮仅对照。若没有训练轮次超过起点，`improved_cd` 为 false。方向、尺寸、MCFE 和测试分数均不参与选轮。
- `val/summary.csv`、`test/summary.csv` 的 `B`、`previous`、`best` 分别对应 B 原始输出、第 21 版、选出的第 23 版。MCFE 按各表参评模型共同有效的测点计算。熔池测试还会合入第 19 版存档的对比结果。
- `refine/directions_train.json` 给出训练标签分布。`directions.csv` 按帧、按面列出决定与实际位移计数。`direction_summary.json` 的 `active_face_decisions` 统计有可动坐标的面，`coordinate_motion` 统计实际移动的坐标分量，`axis_spans.all.over/under` 统计原本偏大或偏小的轴向跨度中有多少改善。以上是计数，不能直接当成方向分类准确率。正式误差以 `summary.csv` 为准。

## 单帧推理

使用缓存可在 CPU 完成推理。输入归一化的 2048×3 float32 数组时需要 B 和 CUDA。输出为新的 8192×3 数组。精修权重已包含冻结的第 21 版几何精修。

```bash
py=/home/zk/anaconda3/envs/scdata-v3/bin/python
"$py" -B -m refine23.inference weld input.npy weld_result.npy
"$py" -B -m refine23.inference fluid compare/phys-liquid-runs/fluid21-v1/refine/cache/val/00000.npz fluid_result.npy
"$py" -B -m unittest discover -s refine23 -t .
```
