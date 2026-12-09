# PSCU、PU-DT、PU-GAT 服务器测试

本机提交并推送测试代码后，在已有训练环境的服务器执行：

```bash
conda activate scdata-v3
cd /home/zk/Gaussian
git pull --ff-only origin main
bash compare/phys_liquid/run_added_test.sh
```

使用现有 `compare/.physliquid-runtime/added_networks/python` 中的 Linux 扩展；不重新安装依赖或训练模型。默认读取 `compare/phys-liquid-training-runs/fluid-added-v3` 的三个 `best.pth`，当前对应 PSCU 第96轮、PU-DT 第391轮、PU-GAT 第66轮。

脚本先对三个网络各做一帧检查，成功后逐个预测完整的10条测试序列、732帧，再计算 CD、MCFE 和三轴尺寸误差。PU-DT 沿用作者成对块推理，共用的坐标变换分别还原到一对块的两个预测。

结果目录：

```text
compare/phys-liquid-runs/20261209_fluid_added_three_best/
    PSCU/status.json
    PU-DT/status.json
    PU-GAT/status.json
    metrics_main_three/summary.csv
    metrics_main_three/summary.json
    metrics_main_three/per_sequence.csv
    metrics_main_three/per_frame.csv
    metrics_main_three/protocol.json
    metrics_main_three/status.json
```

`summary.csv` 中 `CD_x1000`、`MCFE`、`extent_RMSE_percent` 均越低越好。先对每条序列内的帧平均，再对序列等权平均。MCFE 使用三个网络共同有效的参考锚点，同时报告有效帧数、有效序列数及有效比例；有效不足不会填成零。

中断后执行同一条 `bash` 命令即可继续。续跑时脚本、权重和评价配置须保持一致。运行中不要拉取新版本。

需要自定义路径或减少指标计算进程时：

```bash
FLUID_TEST_DATA=/home/zk/fluid_resampling/processed/test_full_boundary_2048_8192_v1 \
FLUID_TEST_RUN=/home/zk/Gaussian/compare/phys-liquid-runs/20261209_fluid_added_three_best \
FLUID_TEST_WORKERS=2 \
bash compare/phys_liquid/run_added_test.sh
```

如果服务器上已有旧四个网络的完整推理输出，可将七个网络放在同一评价集合，重算共同有效区域：

```bash
python -B compare/phys_liquid/evaluate_main_metrics.py \
  --run compare/phys-liquid-runs/20261209_fluid_added_three_best \
  --reference-run compare/phys-liquid-runs/20261204_fluid_four_best \
  --workers 4
```

七网结果位于 `metrics_main_seven/summary.csv`。ANCF-Net 此处仍为原第10轮 best，Grad-PU 未纳入。三网和旧四网各自计算的 MCFE 不能直接拼成同一张最终排名表。
