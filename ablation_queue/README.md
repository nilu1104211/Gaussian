# 先熔池，后流体

在已经跑过 Fluid19 和 Refine23 的服务器仓库执行。默认解释器为 `/home/zk/anaconda3/envs/scdata-v3/bin/python`，可用 `PYTHON_BIN` 指定其他绝对路径。默认使用可见 GPU，可在启动命令前指定 `CUDA_VISIBLE_DEVICES=0`。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
df -h . &&
bash ablation_queue/start.sh --background &&
tail -n 40 -f compare/phys-liquid-runs/ablation-queue-v1/run.log
```

只需启动一次队列。按 Ctrl+C 可退出日志跟踪，后台任务继续。每个数据集先做两批更新和两帧验证的临时预检，再补训 B_CD、四组联合验证、测试、打包。方向监督包含在完整几何精修内。

| 顺序 | 补训 | 原有三组 | 测试汇总 |
|---|---|---|---|
| [熔池](../weld_ablation/README.md) | B_CD 跑 100 轮，每 5 轮用 81 帧验证集选最低整帧 CD | PU-CRN 第 25 轮、B 第 75 轮、Refine23 第 1 轮 | 82 帧等权 |
| [流体](../fluid_ablation/README.md) | B_CD 固定第 50 轮，与 B 对齐 | PU-CRN 第 95 轮、B 第 50 轮、Refine23 第 1 轮 | 732 帧，10 条序列等权 |

- 入口检查流体历史权重和训练数据路径。若有缺失会先打印 `WARNING`，可在熔池运行期间按提示还原。各自预检时会核对权重和数据指纹。Git 只同步代码与说明。
- 如果已用 `bash weld_ablation/start.sh --background` 启动熔池，队列等待它释放锁。等待期间请看 `compare/phys-liquid-runs/weld-ablation-v1/run.log`。成功后自动进入流体。已有完整结果会校验状态、结果包哈希和表格再跳过。
- 任一步失败时队列停止。查看 `compare/phys-liquid-runs/ablation-queue-v1/status.json` 和 `run.log`，解决后重发同一条队列命令。训练从上一完整轮次续跑。不要额外并行启动单项任务。
- 完成时日志显示 `QUEUE completed`。`summary.csv` 中熔池和流体各四行，分别有自己的汇总口径。总包包含两组原有相对路径的结果文件和这张合表，优化器断点、流体逐点误差块留在服务器。

```bash
cd /home/zk/Gaussian
out=compare/phys-liquid-runs/ablation-queue-v1
cat "$out/status.json"
cat "$out/summary.csv"
ls -lh "$out/ablation_results.tar.gz"
```
