# 流体 10 · G2 间距与点对监督实验

每个组都用 seed 42 独立随机初始化，沿用 G2 双角方向、batch 64、三阶段 CD、精修后 L3、锚定 FPS 和固定 Half。首次训练不加载历史权重。同目录再次运行只恢复该组自己的 last.pth。验证时可以读取旧对照模型。

| 组别 | 间距 | 共识前点对损失 |
|---|---|---|
| B | 可学习 | 关闭 |
| C | 原 G2 | 开启 |
| D | 可学习 | 开启 |

## 一次跑完

在服务器 Bash 中执行。每组完成训练、810 帧整帧验证与选轮、732 帧测试和统一指标后，再启动下一组。顺序为 B → C → D。任一阶段失败会停止队列。默认 100 轮。

```bash
cd /home/zk/Gaussian && git pull --ff-only origin main && df -h . && \
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --epochs 100 --background
```

查看日志。按 Ctrl+C 退出查看，训练继续。

```bash
cd /home/zk/Gaussian
r="${FLUID10_OUT:-$PWD/compare/phys-liquid-runs/fluid10-bcd}"
tail -n 30 -f "$r/queue.log"
```

## 预算和分阶段运行

以下是可选用法。一次只启动一条，等前一条退出再执行下一条。重复启动会提示已有任务，第二条命令不会自动排队。

- 先跑 50 轮并逐组验证，暂时保留测试集。用于判断是否值得增加预算。

```bash
cd /home/zk/Gaussian
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --epochs 50 --stage train-val --background
```

- 如果 50 轮就是最终预算，以下命令会逐组训练、选轮和测试。已完成的训练或验证会跳过。

```bash
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --epochs 50 --background
```

- 如果已完成 50 轮，执行下列命令从下一轮继续。先运行 B 的 51–100 轮，重新验证全部候选并测试，然后处理 C、D。若中断，保持代码、环境设置和输出目录不变，重发同一条命令。

```bash
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --epochs 100 --background
```

- 单独跑某组可加 `--group B`、`--group C` 或 `--group D`。单独执行某阶段可加 `--stage train`、`--stage validate` 或 `--stage test`。只测试需要已有该预算的训练和验证记录。

```bash
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --group D --epochs 100 --stage test --background
```

- 短流程检查可加 `--smoke`。每组训练两个小轮次，验证和预演都只用一个验证帧，写入独立 smoke 子目录。服务器首次仍需准备训练集的几何缓存。正式任务不要加此选项。

每 10 轮参加整帧验证。50 轮预算比较 10、20、30、40、50，100 轮预算比较 10 到 100 的全部整十轮。沿用 G1/G2 的 V1 综合筛选与全帧有效的最低 MCFE 补充选轮，遇到缺少 V1 或无合格候选时会记录原因。点块验证最优权重只用于诊断。不同候选集合的共同有效锚点可能略有差异。不得根据测试集成绩选轮。

G2 在历史验证集 50 → 90 轮的 MCFE 从 0.54444 降到 0.53575，P2M ×1000 从 0.45872 降到 0.41356。90 → 100 轮两项略有回退，尺寸仍有改善。新组的最佳轮次需各自验证。每 50,000 步学习率乘 0.7，约在第 43 和第 86 轮发生。配置文件中的 epochs 表示 100 轮计划上限，实际进度看 train/status.json 和 epochs.csv 的最后一行。每轮更新 1,171 次。估算三组 50/100 轮纯训练约 12.7/25.4 小时，另计几何准备、新增损失、整帧验证及测试。旧 G2 完整存档约 0.70 GiB，三组建议预留至少 3 GiB，保留多套测试时需更多。

## 结果与检查

```bash
cd /home/zk/Gaussian
r="${FLUID10_OUT:-$PWD/compare/phys-liquid-runs/fluid10-bcd}"
for g in B C D; do
    echo "===== $g ====="
    for p in train/status.json train/epochs.csv validation-*/half_comparison.csv test*/selection.json test*/metrics/summary.csv; do
        for f in "$r/$g"/$p; do
            if [ -s "$f" ]; then
                echo "$f"
                if [[ "$p" == train/epochs.csv ]]; then tail -n 2 "$f"; else cat "$f"; fi
            fi
        done
    done
done
```

- 每组独立保存 train、validation-10-… 和测试目录。100 轮预算使用 test，50 轮使用 test-e50。test 下的 selection.json、best.pth、metrics/summary.csv 和 metrics/status.json 分别是选轮记录、冻结权重、指标和完整性记录。保留模型预测文件方便日后共同重算。
- 训练会记录 risk_parents、risk_patches、eligible_parents、outside_parents、pair_batches、lambda_pair、train_weighted_pair 和 mean_risk_spacing。C/D 要看整个训练的 pair_effective 是否为 true。若为 false，表示没有检测到有效的范围监督。B 不使用范围损失，对应字段为 null。
- 首次运行 C 会在输出根目录生成 pair_geometry/train_pairs.npz，D 复用。标签只来自训练集。输入来自每轮原有 E0 抽样，沿 H5 行号和 GT 面编号取来源连通分量，球心同步归一化和旋转。训练和验证原始文件保持不变。

## 两个改动

1. B/D 为原 13 通道之外的 64 维隐藏特征拼接 log(s/median)，新增零初始化 1×1 卷积。s 为父点 16 近邻均方根距离。仅当 s 大于块内中位数的三倍时，预测间距的对数系数，限制在 [−log(s/median), 0.1]。切向位移乘 g，二次曲面高度乘 g²，原中心分支与曲面分母保留。
2. C/D 对通过门槛且来源可靠的父点，取两端距来源分量包围球之外的距离，扣去 0.1h 容差、按 h 归一化后用 Smooth L1。两端均值和较大值各占一半。在共享高斯参数头的 128→64 隐藏层上估计梯度比，初始目标比例 5%。先用至多 128 个训练批次寻找 16 个有效梯度比。若不足，用实际训练中的有效批次继续补到 16 个，系数取已有比值中位数乘 0.05。缺少有效批次时会输出警告。原 L3 仍单独在精修层标定。

## 环境

启动脚本只在自己的进程及子进程中清除 PYTHONPATH，并禁用用户级 Python 包。训练、整帧验证和测试采用同一解释器，不再追加旧 PU-Gaussian 和 Phys-Liquid 运行目录。服务器更新代码后可在仓库根目录执行以下检查。

```bash
bash our/PUCRN-Fluid/run_fluid10_bcd.sh --check-env
```

出现 FLUID10_ENV_OK 表示训练、验证、测试入口导入成功，三组模型已用合成点云完成 GPU 前向、反向和推理，Open3D 距离、射线及占据查询也通过。检查不读取训练数据或历史权重，不启动训练，不删除文件。正式数据和批量训练另用 --smoke 检查。此检查仅覆盖 B/C/D。旧 PU-Gaussian 自身的 CUDA 扩展和数据缓存仍由其原流程管理。

脚本默认使用 /home/zk/anaconda3/envs/scdata-v3/bin/python 和 /home/zk/fluid_resampling/processed。允许覆盖 PYTHON_BIN、DATA_ROOT（脚本追加 /processed）、FLUID10_OUT、VAL_WORKERS（默认 2）、METRIC_WORKERS（默认 4）。与旧队列共用 gradpu_l3.lock。同一输出目录禁止混合不同训练配置。

默认沿用 G2 的随机种子和 GPU 设置，浮点运算未必逐位复现。如需开启 PyTorch 确定性算法，在首次训练前执行 `export FLUID10_DETERMINISTIC=1`，所有组和续训均保持该值。此设置可能降低速度。断点保存模型、优化器、调度器、随机状态、梯度标定及轮次历史。中途退出会从最近一次已保存的整轮恢复。
