# 流体 23 · LGSur-Net 与 APU-SMOG

在原熔池 weld5c_v1 和 Phys-Liquid 上分别从头训练。输出目录为 `compare/phys-liquid-runs/fluid23-pair-v1`，与前一批 OUNet、SPU-IMR 分开。LiGAPU 不在队列里。上游模型文件保持原样。

## 同步代码

以已有 Fluid22 的 main 分支为基础。[同步清单](sources.txt) 仅包含本目录和所需上游文件，无需拷贝预训练权重、其他网络或旧版评测程序。若按原 Git 流程同步，在本机仓库根目录执行以下命令。提交时限制路径，避免把已有的其他改动带进去。

```powershell
git add --pathspec-from-file=fluid23_pair/sources.txt
git commit --only --pathspec-from-file=fluid23_pair/sources.txt -m "Add LGSur-Net and APU-SMOG for weld and fluid"
git push origin main
```

## 服务器启动

默认使用 `/home/zk/anaconda3/envs/scdata-v3/bin/python` 以及已有的 PSCU PointNet2 扩展。需要 PyTorch、NumPy、SciPy、h5py、einops、PyYAML 和 Pillow。无需安装旧版 CUDA、timm、pygraph、TensorFlow 或替换现有 pointops_cuda。脚本不安装软件、不下载数据、不自动编译。若有另外的兼容解释器可设 `PYTHON_BIN`。

```bash
cd /home/zk/Gaussian
git pull --ff-only origin main &&
bash fluid23_pair/start.sh --check-only &&
bash fluid23_pair/start.sh --background
```

```bash
out=compare/phys-liquid-runs/fluid23-pair-v1
tail -n 50 -f "$out/run.log"
```

- 队列依次运行熔池 LGSur-Net、熔池 APU-SMOG、熔池汇总、流体 LGSur-Net、流体 APU-SMOG、流体汇总。通过文件锁避免与 Fluid22 的原队列同时执行。若提示旧任务占用，旧任务会继续运行，待它退出后再启动。
- `--check-only` 先检查原名册，在每项任务上执行两个训练批次和一个验证整帧。用预热期内两个非零学习率检查参数更新，检查结果仅记在 check.json。预检的 CD 没有选轮或评价意义。正式训练从第 1 轮重新初始化。
- 单独运行一套可在预检和正式命令末尾都加 `--only weld` 或 `--only fluid`。仅退出 tail 不影响后台任务。用 `cat "$out/status.json"` 查看各任务状态。
- 断线后先看任务是否仍在运行。进程已退出时再执行 `bash fluid23_pair/start.sh --background`，从上个完成轮次恢复。配置、数据指纹或模型实现发生变化会阻止混用。磁盘保留 2 GiB 再加下一次写入余量。不要删除上一轮 last.pth。
- 每个模型在独立进程中运行。任务异常后同域不生成不完整总表，其他独立训练仍可执行。日志结尾的 `DONE fluid23_pair` 表示本次所选任务全部完成。

## 实验设置

| 任务 | 训练来源 | 训练块 | 训练 / 验证 / 测试帧 | 均值 |
| --- | --- | ---: | --- | --- |
| 熔池 | `/home/zk/weld5c_v1` | 5,200 | 650 / 81 / 82 | 帧等权 |
| 流体 | `/home/zk/fluid_resampling/processed` | 74,964 | 6,247 / 810 / 732 | 先序列内平均，再给 10 条测试序列等权 |

可用 `WELD_ROOT`、`FLUID_ROOT` 覆盖根目录。熔池沿用 Fluid19 的稳定参考面与 FPS、KNN 训练点块，缺少 prepared/train.h5 时按相同种子在内存重建并核对坐标。流体使用原 training_patches_256_1024_v1/manifest.json 和 train.h5，正式训练校验全文件指纹。每个进程仅读入一份训练对，流体占用约 1.07 GiB 主存，不写新数据集。

- 每个任务 FP32、100 轮、保留尾批。训练点块 256 → 1024，完整验证和测试 2048 → 8192。坐标变换由稀疏输入的均值和最大半径确定，推理接口仅接收输入。实际推理先按块还原，再由整帧变换还原到评测坐标。
- 每 5 轮完整验证。仅按双向平方 CD × 1000 最低值选权重，相同分数取较早轮。缺帧、非有限值或点数错误会中止该项任务。每轮重设随机种子，每个推理帧使用固定种子。验证集和测试集的流程沿用 Fluid19 和 Fluid22。
- 每个网络的 `config.json`、`epochs.csv`、`last.pth`、`best.pth`、`best_val_frames.csv`、`selection.json`、`test.npy`、`test.json`、`test_frames.csv` 分开存放。完整测试只在选轮结束后执行。已有预测、权重和逐帧表通过校验则跳过重复推理。

## 两个模型的处理

**LGSur-Net**　批量 32，种子 42，Adam，峰值学习率 0.0001，按原版 30/400 的比例预热，余弦衰减到 0.00001。构造和前向同步设为四倍，base_num=4，grid_scale_ratio=0.05。用稠密训练目标的 20 邻域 PCA 估算法向，使用原 100 CD 加正负号不敏感的法向损失。UV 表和网格进入断点，显式指定三维叉乘轴。上游没有完整帧推理入口，此处采用 24 个重叠 256 点块，每批 8 块，合并 24,576 个候选后用普通 FPS 取 8,192 个点。

**APU-SMOG**　批量 16，种子 0，AdamW，峰值学习率 0.0005，预热 10 轮，沿用上游余弦计划与训练增强。保留原重建和上采样两次前向、增强 Chamfer 及精修前后两项投影损失。采用 PyTorch 分块 KNN，SciPy 在 16 邻接图上计算最短路，替代旧 CUDA 接口和 pygraph。按原版 48 块，每次并行 4 块，合并 49,152 个候选后使用普通 FPS。相较逐块推理，批内共享高斯分量抽样索引，随机数序列会变化。保留上游傅里叶位置编码的 no_grad 行为，preenc_to_repr 分支参数没有梯度。预检列出未收到梯度的参数以便复核。

普通 FPS 使用已编译的 PointNet2，在存在近零候选时只平移查索引所用的坐标，避免内核跳过原点附近的有效候选。最终输出从未平移的候选中取得。没有使用参考点补齐输出。

## 评分与验收

[汇总程序](report.py) 在两网测试记录、权重和预测均匹配后，复用 Fluid19 的 CD、MCFE、归一化三轴跨度 RMSE。每帧 1024 个候选测点，三个尺度均有效的共同点必须至少有 717 个。任何一帧不足都会记录在 protocol.json 的 below_717，保留原始预测，不按残缺帧计算均值。查看 `complete` 和任务状态再使用总表。

```bash
out=compare/phys-liquid-runs/fluid23-pair-v1
cat "$out"/{weld,fluid}/{LGSur-Net,APU-SMOG}/selection.json
cat "$out"/{weld,fluid}/summary.csv
cat "$out"/{weld,fluid}/protocol.json
```

每个域保留 summary.csv、per_frame.csv、errors.npz、protocol.json。MCFE 的共同有效点只涵盖本次两网。之后与其他网络合表需要按相同帧和各模型错误数组重新计算共同掩膜。

## 本地验证范围

```powershell
& D:/Anaconda/envs/pufm/python.exe -B -m unittest discover -v -s fluid23_pair -t .
& D:/Anaconda/envs/pufm/python.exe -B -u -m fluid23_pair.run --check-only --only weld
```

本地 RTX 4070 Laptop、Torch 2.5.1、CUDA 12.4。两网在原熔池训练点块上均通过参数更新和整帧推理，预检 PyTorch 显存分配峰值分别约 2874 MiB 和 2508 MiB。另在熔池和流体样例上检查输出数量，在同一验证帧检查权重重载后一致性。未训练充分的输出可能达不到共同测点要求。上述结果仅验证接入与执行路径。完整流体训练和验证文件仅在服务器上待核验。
