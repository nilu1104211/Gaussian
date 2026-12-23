# 熔池 B75 上的整帧几何精修

沿用 `fluid19-v1/weld` 的熔池 B，冻结在验证 CD 选出的第 75 轮。复用流体 21 的 98 参数几何精修头、训练损失和学习率。第 0 轮从熔池旧精修头第 3 轮提取切向与法向两行增益，配合跨块支持和径向分位数生成初始点云。跨块和三轴边界的学习增量从零开始。没有载入流体权重，熔池未额外做流体 20 的单独切向预训练。第 0 轮与旧熔池 55 参数精修模型代表不同方法。

## 启动

服务器应保留 `compare/phys-liquid-runs/fluid19-v1/weld` 下的 `B/best.pth`、`refine/{best.pth,config.json}`。联合测试还需 `test/{protocol.json,per_frame.csv,errors.npz}`。自动查找 `/home/zk/weld5c_v1` 或仓库内的 `data/weld5c_v1`，也可用 `--root` 指定数据目录。默认使用 `/home/zk/anaconda3/envs/scdata-v3/bin/python`。首次补齐候选点缓存需要 CUDA，精修阶段使用 CPU。

```bash
cd /home/zk/Gaussian &&
git pull --ff-only origin main &&
bash weld21/start.sh --check-only &&
bash weld21/start.sh --background --epochs 20 --workers 8 --lr 0.0001 --test
```

`--check-only` 在临时目录用 8 帧做一次训练更新、2 帧做验证，退出时清理短测文件。正式训练时，B 的每次前向同时保留跨块候选点及锚定 FPS 编号。全部 2,048 个输入点保留，新增 6,144 点。旧实验的点云缺少合并前候选，首次运行会重算 B 预测，完整缓存约 260 MiB。

```bash
out=compare/phys-liquid-runs/weld21-v1
tail -f "$out/run.log"
```

看到 `DONE` 表示所请求的阶段已结束。Ctrl+C 只会退出日志跟踪。中断后重新执行上面的正式启动命令，程序复用已校验的缓存并从上个完整轮次恢复。修改代码或配置后用 `--out` 指定其他目录。

## 训练与比较

- 训练 650 帧，每批 8 帧，Adam 学习率 0.0001。目标为双向平方 CD 加 0.5 倍局部切平面误差及 0.002 倍标定后的三轴跨度 RMSE。训练跨度使用完整修复面上的 8,192 个参考点估计。验证与测试使用已保存的参考跨度和曲率参考点云。
- 验证 81 帧，按帧等权平均。第 0 轮只作对照，第 1 至 20 轮仅按验证 CD 最低选优，平分取较早轮。逐轮 MCFE 使用原测点掩码与第 0 轮及当前轮共同有效的位置。汇总表使用所有参评方法共同有效的位置。
- `--test` 在选优和验证复核完成后评价 82 帧。省略该参数只训练和验证。以后在相同配置上追加 `--test`，程序复用已选权重。历史八个对比网络和旧 B、旧精修均来自原熔池归档。已有样例曾参与历史分析，这组数据适合比较版本差异。
- 汇总中的 `B` 是本次冻结主干的原始输出，`initial` 是第 0 轮，`best` 是验证 CD 选中的精修结果。`B_fluid19` 和 `B_refine20` 分别是此前的原始 B 和旧的 55 参数精修结果。检查 `test/protocol.json` 中的 `B_comparison` 可核对跨环境复算差异。

```bash
out=compare/phys-liquid-runs/weld21-v1
cat "$out/refine/selection.json"
cat "$out/val/summary.csv"
cat "$out/test/summary.csv"
```

## 回传

在服务器仓库根目录，联合测试结束后执行以下命令。压缩包包括权重、日志、指标和测试预测，不包含可重建的候选点缓存。

```bash
tar -czf weld21_results.tar.gz -C compare/phys-liquid-runs/weld21-v1 \
  run.log refine/{config.json,epochs.csv,selection.json,best.pth,final.pth} val test
```

解压至本机 `D:\dkwork\Gaussian\compare\phys-liquid-runs\weld21-v1`。
