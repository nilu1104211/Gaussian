# LiGAPU 服务器训练 · 熔池与 Phys-Liquid

沿用 Fluid23 两个高斯对比网络的干净输入、数据划分、验证选轮和测试方法。默认单卡串行，先熔池、后流体。两项任务分别随机初始化、独立选权重。只训练和测试 4 倍。不会加载本机试跑权重，也不会启动 16 倍、抗噪或其他网络任务。

## 1. 同步和依赖

使用已有的 Gaussian 主仓库及 Fluid19、Fluid22、Fluid23 的公共代码。[同步清单](sources.txt) 只选本目录的脚本和必要上游源码，排除本机依赖、点云、权重和历史实验。拉取 main 后即可使用，无需另传 LiGAPU 仓库。

在服务器执行以下命令。若四个包已装好，跳过两条 pip 命令。第一条安装三个 CUDA 扩展，第二条补 PyG 2.6.1 及缺少的 Python 依赖。只用现有的 scdata-v3，复用缓存中的 pufm_pointops.so。训练脚本不创建 Python 环境、不安装软件、不自动编译。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main
PY=/home/zk/anaconda3/envs/scdata-v3/bin/python
"$PY" -B -m pip --isolated install --no-cache-dir --no-deps --no-compile --require-hashes -r fluid25_ligapu/requirements-server.txt
"$PY" -B -m pip --isolated install --no-cache-dir --no-compile --only-binary=:all: torch-geometric==2.6.1
```

## 2. 预检、训练和恢复

在服务器仓库根目录、GPU 空闲时执行。队列锁防止同一输出目录重复启动，不会停止其他 GPU 任务。需要选卡时可先设置 CUDA_VISIBLE_DEVICES。

```bash
cd /home/zk/Gaussian
bash fluid25_ligapu/start.sh --check-only &&
bash fluid25_ligapu/start.sh --background
```

预检核对三个划分的帧数与互斥关系。每域从训练集前 64 块取两个批次更新，中间执行一帧完整验证和一次权重、优化器回读。临时权重随预检结束清除。出现 `CHECK COMPLETE` 后才会执行上述第二条命令。预检不会参加选优。

```bash
out=compare/phys-liquid-runs/fluid25-ligapu-4x-v1
cat "$out"/check.json
cat "$out"/status.json
tail -n 50 -f "$out/run.log"
```

- 退出 tail 不停止任务。日志末尾 `DONE LiGAPU 4x` 表示所选任务均已完成。可在两条启动命令末尾都加 `--only weld` 或 `--only fluid`。
- 12 GiB 服务器默认批量 20。预检打印开始时的可用显存、PyTorch 分配和预留峰值。按本机批量 8 和 16 的实测数据线性估算，20 和 24 的分配峰值约为 8.5 和 10.2 GiB，实际以服务器预检为准。若显存不足，在预检和正式命令末尾都加 `--batch 16`。只有在开始正式训练前才尝试 `--batch 24`。更大批量减少每轮更新次数，实际吞吐量和精度需要实测。
- 中断后以原参数重发同一条后台命令，从最近一次已保存的训练批次继续。验证中断时重做该轮完整验证，已完成的训练批次不重复。测试中断时重做该域测试，完整且哈希匹配的测试结果会复用。
- 源码、训练数据、验证顺序、依赖版本、PointOps 二进制或训练配置变化时会阻止混用。另开实验可先 `export OUT_DIR="$PWD/compare/phys-liquid-runs/fluid25-ligapu-4x-v2"`，随后在同一终端预检并启动。使用新目录时相应调整上面的 out。
- 默认熔池位置为 `/home/zk/weld5c_v1`，流体为 `/home/zk/fluid_resampling/processed`。可设置 WELD_ROOT 和 FLUID_ROOT。流体要求原 training_patches_256_1024_v1/train.h5 及 manifest.json，程序拒绝本机诊断子集。熔池优先读原 Fluid19 的 prepared/train.h5，缺少时按原协议在内存构建并核对指纹。

## 3. 实验和输出

| 设置 | 熔池 | Phys-Liquid |
| --- | ---: | ---: |
| 训练 / 验证 / 测试帧 | 650 / 81 / 82 | 6,247 / 810 / 732 |
| 每轮训练块 | 5,200 | 74,964 |
| 默认批量 20 时每轮步数 | 260 | 3,749，尾批 4 块 |
| 验证和测试聚合 | 各帧等权 | 先序列内平均，再序列等权 |

- FP32，100 轮，种子 21。训练点块 256 → 1,024，按输入中心和最大半径归一化。采用作者的成对三轴随机旋转、0.8 至 1.2 倍缩放、中点插值、查询点扰动和局部几何完整性损失。Adam 初始学习率 0.001，每满 20 轮减半。查询点扰动用于距离训练，输入未加入 Fluid24 的噪声。
- 整帧只传入 2,048 个输入点，插值到 8,192 点，取 24 个重叠的 1,024 点块，固定网络参数做 10 次查询坐标梯度更新，再合并并用 FPS 取 8,192 点。验证后恢复参数可训练状态。保留本机验证过的 316 通道适配和上游双流连接，详见 [结构核对](README.md#保留的结构与改动)。
- 每 5 轮完整验证一次，按双向平方 CD × 1000 最小值选优，分数相同取较早轮。选完才加载最佳权重做完整测试。结果放在 `$out/{weld,fluid}/LiGAPU/`。每 500 步、验证前和轮末原子覆盖 last.pth，另存 best.pth。不会保留每轮权重、训练数据副本或逐轮验证预测。写入前检查至少保留 2 GiB 和本次写入余量。
- 每域保存 config.json、epochs.csv、best_val_frames.csv、selection.json、test.npy、test.json 和 test_frames.csv。上一级目录保存 summary.csv、per_frame.csv、errors.npz 及 protocol.json。两套测试点云合计约 76.3 MiB。若某帧有效曲率测点少于 717 个，保留原始预测并报告帧号，不用残缺帧计算均值。
- 单网报告含 CD、MCFE 和三轴跨度 RMSE。与其他网络横向比较 MCFE 时，须在相同帧和相同测点上对各网有效掩膜重新求交集。查看结果前检查 protocol.json 中的 complete。

```bash
cat "$out"/{weld,fluid}/LiGAPU/selection.json
cat "$out"/{weld,fluid}/summary.csv
cat "$out"/{weld,fluid}/protocol.json
```

## 4. 本机验证范围

批量 8 时已分别用真实熔池训练点块和流体诊断训练点块做参数更新、重载和一帧 2,048 → 8,192 验证。熔池批量 16 通过一次预检，峰值约 6,939 MiB，第二次因本机显存紧张而停止。小规模熔池训练验证了验证前中断、恢复、选轮、读取最佳权重及已完成测试的复用。正式服务器依赖、完整流体训练文件及 100 轮结果仍需服务器实跑确认。
