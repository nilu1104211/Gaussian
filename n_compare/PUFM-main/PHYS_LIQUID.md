# PUFM 在 Phys-Liquid 上的 4× 实验

流体入口为 `run_fluid.py`，训练和模型调用分别在 `fluid_train.py`、`fluid_native.py`。使用 [Holmes-Alan/PUFM 的固定版本](https://github.com/Holmes-Alan/PUFM/tree/c8b28c6e956de8265f7fed59b99cbf64cbca6f3a)，保留上游模型、数据增强和 CUDA 源码。运行时依赖本项目 `compare/` 下的公共代码。无需下载作者的训练集或预训练权重。

## 服务器启动

在已有的 Gaussian 服务器仓库执行。若先前手动解压过旧版 PUFM，请先确认本地没有未追踪的同名代码阻止拉取。保留需要的修改。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main
out=compare/phys-liquid-runs/fluid12-pufm
mkdir -p "$out"
nohup bash n_compare/PUFM-main/run_fluid.sh >> "$out/run.log" 2>&1 < /dev/null &
echo "$!"
tail -f "$out/run.log"
```

`Ctrl+C` 只会退出日志跟踪。入口使用 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，也可通过环境变量 `PYTHON` 指定。脚本先检查数据和显存，在独立子目录跑两个训练批次、一帧整帧验证、推理和指标计算。检查失败会停下，不会自行改小 batch。通过后依次训练、测试、评测。中断后重复启动命令可从上个完整轮次恢复。训练启动前请确认 GPU 空闲。

## 与官方代码的对应关系

流体实验默认训练 **100 轮**。[官方训练入口](https://github.com/Holmes-Alan/PUFM/blob/c8b28c6e956de8265f7fed59b99cbf64cbca6f3a/train_pufm.py#L199-L226)通过 `reset_model_args` 将训练轮数设为 500。[AAAI 论文](https://ojs.aaai.org/index.php/AAAI/article/view/37685)未明确给出实际训练轮数。已启动的进程仍按原配置运行。若旧目录已保存 500 轮配置，新实验可加 `--run compare/phys-liquid-runs/fluid12-pufm/pufm_w_attn_e100` 单独保存。

| 项目 | 流体默认值 |
| --- | --- |
| 模型 | PUFM_w_attn，从头训练 |
| 轮数、每批样本、随机种子 | 100、128、21 |
| 训练加载 | 4 个 worker，打乱顺序，保留最后的不足批次 |
| 优化 | Adam，固定学习率 0.0001，默认 betas，无权重衰减 |
| 输入 | 原版 PUDataset 归一化及增强，从目标 1,024 点随机抽取 256 点 |
| 训练目标 | 中点插值、余弦时间采样、噪声系数 0.01，EMD 参数 0.01 和 100 次迭代，平方误差求和 |
| 参数更新 | FP32、GradScaler、关闭 autocast，EMA 系数 0.995，沿用作者的 2,000 步预热 |
| 验证 | 每轮验证，batch 1，整帧插值后执行 5 步 Euler 更新，计算双向平方 CD 均值 |
| 选轮 | 按所有验证帧的平均 CD 最小保存主模型，EMA 副本只存入续训断点 |

上游分别写死了 PU1K 训练路径和 PU-GAN 测试路径，训练入口还缺少 `up_rate`。流体入口明确设为 4×，以独立的流体验证集选轮，测试集不参与训练或选轮。为降低显存峰值，默认在反向传播时重新计算四个 PointNet++ 阶段，重算使用独立的 BatchNorm 缓冲区。训练仍用同一批 128 个点块，不进行梯度累积。显存充足时可加 `--no-recompute`。GPU 算子和软件版本可能造成数值差别。

## 数据与结果

- 默认数据根目录为 `/home/zk/fluid_resampling/processed`。校验 `training_patches_256_1024_v1/manifest.json` 与 B 记录的指纹，以及 `train.h5` 和 `val.h5` 的哈希。训练集有 80 个序列、6,247 帧和 74,964 个点块，每轮 586 批。
- 验证读取 `val_full_boundary_2048_8192_v1` 的 810 帧成对 XYZ，并核对其与点块清单的帧归属。测试读取 `test_full_boundary_2048_8192_v1` 的 732 帧，沿用作者 `eval_pufm.py` 的 4× 推理，2,048 点输入，24 个邻域，每个邻域 1,024 点，5 步更新后合并并 FPS 到 8,192 点。
- 训练状态保存在 `compare/phys-liquid-runs/fluid12-pufm/pufm_w_attn/train/status.json`，同目录有 `best.pth` 和 `last.pth`。测试预测在 `pufm_w_attn/test/predictions/`。
- 如有完整的 `compare/phys-liquid-runs/fluid10-bcd/B/test/B-scratch-e50-half` 预测，脚本会联合评测并生成 `pufm_w_attn/metrics_with_B/summary.csv`。若未找到完整预测，生成 `pufm_w_attn/metrics/summary.csv`。比较 MCFE 和厚度误差时以同一张共同测点表为准。原 27 组表保持不变。

## 分步执行

```bash
cd /home/zk/Gaussian
PY=/home/zk/anaconda3/envs/scdata-v3/bin/python
PU=n_compare/PUFM-main/run_fluid.py
"$PY" -u "$PU" smoke
"$PY" -u "$PU" train
"$PY" -u "$PU" test
"$PY" -u "$PU" metrics --with-b
```

仅评测 PUFM 时去掉 `--with-b`。要运行无注意力的基础版，给各阶段加 `--model pufm`，结果会写入独立目录。更改已有训练配置时请用 `--run` 指定新目录。

## Linux CUDA 扩展

程序优先复用现有的 pointops 和 Chamfer 扩展。需要编译时，训练和单独测试均会查找项目的 CUDA 工具链及 Python 环境内的 NVIDIA 头文件。作者的 EMD 单独编译为 `pufm_emd_128`。

如果旧版在 `pointops_api.cpp` 报 `cusparse.h: No such file or directory`，拉取更新后重新启动即可。新版在无法加载现有 pointops 时，把编译副本放入 `compare/.physliquid-runtime/pufm/pointops_src`，只引用所需的 CUDA 流接口，再编译为 `pufm_pointops`。无需清理旧编译目录或更换 PyTorch。首次编译可能需要几分钟，日志出现 `pointops` 及扩展路径表明已加载。
