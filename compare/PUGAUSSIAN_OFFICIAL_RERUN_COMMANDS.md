# PU-Gaussian 官方数据与官方训练循环重跑命令

日期：2026-12-01。

本轮只重跑 PU-Gaussian 的 PU-GAN、PU1K 两组，顺序为 PU-GAN 后 PU1K。使用新的数据目录与实验目录；E0、E6、Grad-PU、RepKPU 和已有结果保留。

## 这次运行的实际流程

`run_pugaussian_official_training.sh` 自动串联：

1. 核对现有固定测试集：PU-GAN 27 个、PU1K 127 个。
2. 直接运行三份官方数据生成脚本，保留中间 XYZ，再生成四密度 H5。
3. 直接执行 `PU-Gaussian-main/train.py` 的顶层训练循环：保留官方 `train_test_split(test_size=0.1)` 和每轮验证，不使用旧 native worker。
4. 每个数据集从头训练 200 轮，100 轮 Gaussian + 100 轮联合训练，batch=32、初始 lr=0.001、每 50000 step 乘 0.7。
5. 按用户要求，用第二阶段验证集 CD 最小值选择 `best.pth`，同时保存第 200 轮的 `final.pth`。
6. 对 best、final 分别调用官方 `test.py`，6× 采样、两次 refinement、最终输出 4×。
7. 两套权重分别统一评价 CD、HD 相加、P2F，生成该新实验的 `summary.csv`：两个数据集共四行结果。

本地 `train.py` 根据作者补充说明将 Gaussian 采样数设为第一阶段 20、第二阶段 6；按本次用户要求增加验证 CD 选 best 和独立 final 保存。模型、训练损失和 Adam 实现未改。命令显式设置阶段长度为 100+100，避免公开默认参数中的 1+199 / 固定采样数遗漏。

沿用现有服务器运行环境，不能称为连作者当时环境与未披露权重选择过程都完全相同。best 和 final 的测试进程均先初始化 seed=42，再执行原有官方 `test.py`，没有逐物体重新设 seed；使两套权重使用相同的起始随机条件。主指标公式及测试文件保持一致。本轮质量是否恢复，仍须根据训练后的结果判断。

## best / final 的具体规则

- 保留官方 90% 训练、10% 验证划分。
- 选模指标是 `PointCloudModel.validate()` 返回的验证 patch 双向平方 CD ×1000，不是训练 total loss，也不是测试集 CD。
- 每个 batch 的验证 CD 按实际样本数加权，避免最后不足一批的样本被过度加权。
- 只在第二阶段（第 101～200 轮）选 best，避免第一阶段尚未训练 refinement 的权重进入最终候选。
- CD 严格下降才更新 best；相同值保留较早轮次。
- `best.pth`、`final.pth` 都是可直接加载的纯网络 `state_dict`。periodic checkpoint 也仍保留。
- `checkpoint_selection.json` 保存验证 CD 历史、best / final 的 1-based 轮次、验证 CD、文件名和 SHA256；明确记录测试集未参与选模。
- 这里沿用官方验证路径：一次 refinement 后在 eval 模式 FPS 到 4×；整物体测试仍沿用 `forward_test()` 的两次 refinement。这两个路径的区别不因新增选模而改变。
- 本次新增的 best 规则属于用户指定的复现协议，不能写成作者公开 `Best.pth` 已证实使用的选择规则。

## 1. 本机上传 Git（PowerShell）

每条命令单独执行：

```powershell
cd D:\dkwork\Gaussian
git add -- compare/prepare_pugaussian_official_data.py compare/tests/test_pugaussian_official_data.py compare/PUGAUSSIAN_OFFICIAL_DATA_COMMANDS.md compare/run_pugaussian_official_training.sh compare/PU-Gaussian-main/train.py compare/PU-Gaussian-main/configs.py compare/PU-Gaussian-main/checkpoint_selection.py compare/tests/test_pugaussian_official_training.py compare/PUGAUSSIAN_OFFICIAL_RERUN_COMMANDS.md
git diff --cached --stat
git commit -m "Select PU-Gaussian best by validation CD and retain final weights"
git push origin main
```

本条命令显式列出本轮所需的九个文件；已上传且未变化的文件不会重复进入提交。不使用 `git add .`。`compare/pucrn_pretrained_provenance.json` 和其他历史文档、未跟踪文件不属于本次改动。

## 2. 服务器拉取与只读检查（Bash）

```bash
cd ~/Gaussian
conda activate scdata-v3
pgrep -af '[p]ython.*(native_training_worker|retrain_worker|train[.]py|generate_dataset[.]py|prepare_pugan[.]py|prepare_pu1k[.]py)' || true
df -h .
```

若有仍在运行的训练 / 数据生成进程，先核对其任务；本文没有提供自动停止命令。已有新任务正在运行时，不在同一 checkout 拉取或改训练源码。

确认当前没有运行中的相关队列后：

```bash
git pull --ff-only
git log -3 --oneline
python -B -m unittest discover -s compare/tests -p 'test_pugaussian_official*.py' -v
bash -n compare/run_pugaussian_official_training.sh
```

## 3. 服务器需要删除什么

**没有必须删除的内容。**新的实验目录不会覆盖旧权重，新的官方数据目录不会复用旧的自建 Gaussian H5。

必须保留：

- 原始 PU1K、PU-GAN mesh；原始发布 H5。
- `data/native_20261127_seed42/PU1K/test`。
- `data/native_20261127_seed42/PU-GAN/test`。
- `compare/.pugaussian-runtime` 及训练环境。
- 官方预训练权重、旧 native 实验权重、日志、预测、指标。

旧自建 Gaussian H5 只有下面两个是本轮不再依赖的可选清理项：

```text
data/native_20261127_seed42/gaussian/pu1k_x20.h5
data/native_20261127_seed42/gaussian/pugan_x20.h5
```

空间足够可保留；删除会失去这两份历史训练数据，但不需要删除对应 recipe / manifest。若必须腾空间，先确认旧队列完成，再使用共享训练锁只删除这两个明确文件：

```bash
cd ~/Gaussian
du -h data/native_20261127_seed42/gaussian/pu1k_x20.h5 data/native_20261127_seed42/gaussian/pugan_x20.h5
flock -n compare/.pugaussian-runtime/training.lock rm -f -- data/native_20261127_seed42/gaussian/pu1k_x20.h5 data/native_20261127_seed42/gaussian/pugan_x20.h5
```

拿不到锁时不会删除。不要删除整个 `data/native_20261127_seed42`，本轮仍使用其中的固定测试文件。也不要删除整个旧实验目录；需要保留失败结果和官方权重对照证据。

## 4. 一条后台命令串联生成、训练和评价

使用新的 run 名称：

```bash
cd ~/Gaussian
conda activate scdata-v3
mkdir -p compare/native-runs
PUGAUS_RUN="compare/native-runs/pugaussian-official-$(TZ=Asia/Shanghai date +%Y%m%d-%H%M%S)"
nohup bash compare/run_pugaussian_official_training.sh --run-dir "$PUGAUS_RUN" > "${PUGAUS_RUN}.launch.log" 2>&1 &
echo "PID=$! RUN=$PUGAUS_RUN"
tail -n 60 -f "${PUGAUS_RUN}.launch.log"
```

自动生成的数据根目录为 `data/pugaussian_official_20261201`。若它已由本入口完整生成，会核对指纹后复用。若是其他流程留下的同名目录，入口拒绝覆盖。

已经使用其他官方数据目录时，可以显式设置：

```bash
nohup bash compare/run_pugaussian_official_training.sh --run-dir "$PUGAUS_RUN" --data-dir data/另一个官方数据目录 > "${PUGAUS_RUN}.launch.log" 2>&1 &
```

上面两种启动方式只选一种，同一个 run 不重复启动。脚本要求新的 run 目录，使用共享训练锁，不会自动停掉其他任务。

## 5. 查看阶段和实际进度

总启动日志记录阶段；官方脚本详细日志在各自文件中。生成和训练阶段可能长时间只更新详细日志。

```bash
cat "$PUGAUS_RUN/status.txt"
tail -n 30 data/pugaussian_official_20261201/pugan_surface.log
tail -n 30 data/pugaussian_official_20261201/pugan_patches.log
tail -n 30 data/pugaussian_official_20261201/pu1k_surface.log
tail -n 30 data/pugaussian_official_20261201/pu1k_patches.log
```

进入训练阶段后：

```bash
tail -n 40 -f "$PUGAUS_RUN/pugan/train.log"
tail -n 40 -f "$PUGAUS_RUN/pu1k/train.log"
```

尚未进入的阶段，其日志文件可能还不存在。`Ctrl+C` 结束 `tail -f`，不会停止后台脚本。

完成后查看：

```bash
cat "$PUGAUS_RUN/status.txt"
cat "$PUGAUS_RUN/summary.csv"
```

主要输出：

```text
<PUGAUS_RUN>/protocol.json
<PUGAUS_RUN>/pugan/checkpoints/
<PUGAUS_RUN>/pu1k/checkpoints/
<PUGAUS_RUN>/<dataset>/checkpoints/best.pth
<PUGAUS_RUN>/<dataset>/checkpoints/final.pth
<PUGAUS_RUN>/<dataset>/checkpoints/checkpoint_selection.json
<PUGAUS_RUN>/<dataset>/best_checkpoint.txt
<PUGAUS_RUN>/<dataset>/final_checkpoint.txt
<PUGAUS_RUN>/<dataset>/test/best/xyz/
<PUGAUS_RUN>/<dataset>/test/best/metrics/
<PUGAUS_RUN>/<dataset>/test/final/xyz/
<PUGAUS_RUN>/<dataset>/test/final/metrics/
<PUGAUS_RUN>/summary.csv
<PUGAUS_RUN>/completed.json
```

## 6. 中断与恢复范围

数据生成支持分阶段继续：

```bash
python -u compare/prepare_pugaussian_official_data.py --output-root data/pugaussian_official_20261201 --resume
```

官方顶层训练脚本保存的 checkpoint 是网络参数，不包含完整 Adam / scheduler / RNG 状态；本轮没有把它改造成旧 native worker 的完整续训机制。因此不能把旧的 `--resume-run` 用在本轮官方训练上，也不承诺训练中途可以无损恢复。训练中断时保留新 run 目录、`status.txt` 和对应 `train.log`，据实际阶段处理。

新加源码文件及阶段采样修正会改变源码指纹；不要把它们套用为旧 native 运行的 IO-only 兼容升级。

如果已上传先前的“只测 final”版本，需要重新提交和拉取本次更新，在新的 run 目录启动。运行中的旧进程不会自动获得已过去轮次的 best 权重，不在其运行中改源码。
