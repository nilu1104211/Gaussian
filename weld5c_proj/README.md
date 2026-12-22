# 流体 18 · 熔池方案 C 的半权重 L3 与轮廓投影消融

依次训练 `B_half`、`B_half_cover_proj`，每组从头训练一次，复用原始 650 训练帧和 81 验证帧。程序校验原数据清单，训练和选轮均不在 82 帧测试集上推理。输出目录是 `compare/phys-liquid-runs/weld5c-proj-v1/`。不要求服务器有旧 B 或 PU-CRN 权重。

| 组 | L3 倍率 | 覆盖项 | 轮廓项 |
|---|---:|---:|---|
| B_half | 0.5 | 0 | 无 |
| B_half_cover，历史冻结对照 E0 | 0.5 | 0.25 | 无，本次不训练 |
| B_half_cover_proj | 0.5 | 0.25 | 精修后单侧投影约束 |

## 从本机上传

在 Windows PowerShell 中运行。Git 只提交新增目录，其他未提交文件保持原样。

```powershell
Set-Location D:\dkwork\Gaussian
git add -- weld5c_proj
git commit -m "Train weld B_half and B_half_cover_proj with paired validation selection" -- weld5c_proj
git push origin main
```

本机已生成下面两个辅助文件。原始数据不变。分别把文件放入服务器已有的 `train` 和 `val` 子目录即可。以下命令按 SSH 用户 zk、默认端口 22 编写。若使用其他端口，在两条 scp 命令的 scp 后加 `-P 端口号`。也可通过平时传文件的工具复制。

```powershell
$server = Read-Host "服务器 IP 或域名"
scp .\data\weld5c_v1\train\contours_v1.h5 "zk@${server}:/home/zk/weld5c_v1/train/"
scp .\data\weld5c_v1\val\weld18_refs.npz "zk@${server}:/home/zk/weld5c_v1/val/"
```

| 文件 | 内容 | 读取阶段 |
|---|---|---|
| `train/contours_v1.h5` | 650 帧的完整二维占据掩膜、外圈置信度和来源校验 | 仅投影组用于训练 |
| `val/weld18_refs.npz` | 历史验证预测，B60、PU25、E0 第 40、50、100 轮 | 校验和统一选轮 |

两个文件分别约 0.5 MiB、35.1 MiB，位于 Git 忽略的本机数据目录。校验失败时检查文件路径和传输完整性。训练时将轮廓展开到主存，距离场和置信度合计约 1.27 GiB。

## 服务器运行

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash weld5c_proj/start.sh --verify-only --data /home/zk/weld5c_v1 &&
bash weld5c_proj/start.sh --background --data /home/zk/weld5c_v1 &&
tail -f compare/phys-liquid-runs/weld5c-proj-v1/queue.log
```

默认 Python 为 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可通过 `PYTHON_BIN` 覆盖。默认单卡串行。两组各做两步更新和一帧验证的短测，短测不写训练权重。随后正式训练，每组 100 轮，每轮 80 步，批量 64，种子 42，每 5 轮保存权重和验证预测。原始双目和拟合表面各 32 块。两组完成后用 CPU 统一选轮，日志出现 `DONE` 和汇总路径才算完成。Ctrl+C 退出日志跟踪，后台队列继续运行。

- 中断时重跑相同的后台启动命令。按各组的 `last.pth` 从最后完整轮次续训，已完成的组跳过训练。请保留 `epochs/`、`val/`、`epochs.csv`、`config.json` 和 `last.pth`。
- 只做短测用 `--check-only`，显存小的机器可配合 `--small` 使用批量 2。正式训练固定 64。
- 若暂缺验证参照，`--train-only` 可在仅补训练轮廓后训练两组。补齐验证参照后运行 `bash weld5c_proj/start.sh --select-only --data /home/zk/weld5c_v1`。已完成的训练也可单独重做选轮。验证默认使用 4 个 CPU 进程，可加 `--workers 2`。
- 本地选轮可将每组的 `epochs/`、`val/`、`epochs.csv` 和 `config.json` 回传到同名目录，使用 `D:\Anaconda\envs\pufm\python.exe -B weld5c_proj/run.py --select-only --data data/weld5c_v1`。同一环境和源码文件内容必须与训练配置相符，路径和行尾允许不同。

## 如何读取结果

每组保存 `best_cd.pth`、`best_joint.pth`、`final.pth` 以及 `selection.json`。两种规则选中同一轮时仍保留两份文件。兼容文件 `best.pth` 指向联合选优内容。历史五份参照固定原轮次，和 40 个候选按每帧共同有效曲率锚点复算。每帧至少 717 个有效锚点。整帧保留 2,048 个输入点，锚定 FPS 补到 8,192 点，Half、T5 关闭。

- 最低 CD 在各自 20 个候选中选择验证平均 CD 最低的轮次，同分取更早轮次。
- 联合选优沿用 B60 门槛。CD 至多高 1%，尺寸和 HD 至多高 2%，未输入点误差不增加。通过门槛后按 MCFE、CD、轮次升序选择。若没有达标轮次，保存最大相对超限最小的候选供诊断。`passes` 要求同时过门槛且 MCFE 优于 B60。请结合 `eligible_epochs` 和 `recommendation` 解读结果。
- `final.pth` 始终取第 100 轮，供固定预算比较。
- `validation/summary.csv` 汇总 45 组结果。`by_source.csv` 分形态学和共享模板两组。`per_frame.csv` 与 `masks.npz` 保留逐帧指标及测点掩码。评估覆盖项时比较 B_half 与相同选优的 E0，评估轮廓项时比较 E0 与 B_half_cover_proj。两组新实验之间有两处差异。
- `epochs.csv` 记录各损失、系数、激活点数和图外点数。`B_half_cover_proj/projection_calibration.json` 记录正式标定时使用的有效批次数和梯度比例分位数。短测用精简样本和一次有效梯度，短测系数不用于正式训练。

## 投影监督与复核

仅拟合表面块的 1,024 个精修点参加轮廓项。恢复右乘旋转前的坐标，按原 256 点中心和半径还原到相机坐标，投影到左视图零起点像素。投影分母 Z 停梯度。使用外正内负的距离场，将超过 0.5 像素的部分送入 Smooth L1 后乘最近轮廓置信度，分母为全部表面候选点数。未通过置信筛选的位置权重为零。置信度沿用支撑距离不超过 30 像素、指数衰减长度 12 像素，排除 ROI 外、饱和、旧试验排除区与图像裁断边。轮廓是弱标签。原 CD、L3 和未输入点覆盖项继续使用原始权重。

正式训练前，在相同初始化上用 32 个有效批次的精修层梯度范数比中位数乘 0.05 标定投影权重。还原初始模型和随机状态再开始训练，续训使用存档系数。推理保持原 B 结构，不要求轮廓文件。

仅当本机辅助文件丢失且持有完整稳定面、映射和旧验证预测时，才需要重新导出。服务器无需运行下列导出命令。

```powershell
& D:\Anaconda\envs\pufm\python.exe -B weld5c_proj/contours.py --data data/weld5c_v1
& D:\Anaconda\envs\pufm\python.exe -B weld5c_proj/selection.py export --data data/weld5c_v1
& D:\Anaconda\envs\pufm\python.exe -B -m unittest discover -s weld5c_proj -p "test_*.py" -v
```
