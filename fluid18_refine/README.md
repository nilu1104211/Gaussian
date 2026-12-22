# 流体 18 · 冻结 B 训练整帧精修模块

每个数据集单独训练 55 个参数。原有 B 权重按 SHA-256、轮次校验，固定为推理模式。锚定 FPS 保留全部 2,048 个输入，补入 6,144 个新增点，不做 Half。仅使用训练集和验证集，不读测试帧。

## 服务器运行

在 /home/zk/Gaussian 下执行。默认使用 /home/zk/anaconda3/envs/scdata-v3/bin/python。如环境不同，将 PYTHON_BIN 设置为解释器的绝对路径。预检读取前 8 个训练帧和前 2 个验证帧，做一轮短训练和检查点回读。临时文件与正式目录分离。

~~~bash
cd /home/zk/Gaussian
git pull --ff-only origin main
bash fluid18_refine/start.sh weld --smoke &&
bash fluid18_refine/start.sh --background weld --epochs 20
tail -f compare/phys-liquid-runs/fluid18-refine-v1/weld.log
~~~

只跑流体时换成 fluid。两套都跑时可改用下列命令，按熔池、流体顺序运行，分别缓存和选轮。同一数据集只需启动一个任务。

~~~bash
bash fluid18_refine/start.sh both --smoke &&
bash fluid18_refine/start.sh --background both --epochs 20
tail -f compare/phys-liquid-runs/fluid18-refine-v1/both.log
~~~

中断后再次执行同一条后台启动命令，已有预测逐帧复用，训练从最后一个完整轮次恢复。若同一目录已有任务，文件锁会拒绝重复运行。数据、权重、代码或关键超参数改变时应指定新的 --out 目录。可以通过 --epochs 增加总轮数。--workers 控制 CPU 线程数，--batch 控制每次更新的整帧数，二者默认均为 8。

## 服务器已有文件

- 熔池需要 /home/zk/weld5c_v1 下的 frames.csv、policy.json、train/whole_4x.h5 和 val/eval_4x.h5。权重在 compare/phys-liquid-runs/weld5c-proj-v1/B_half_cover_proj/best_cd.pth，第 90 轮。优先读取同一运行目录的 validation/masks.npz，缺失时使用验证 H5 中的 original_common_mask。请查看 selection.json 中实际记录的测点来源。
- 流体需要 /home/zk/fluid_resampling/processed 下完整的 train_full_boundary_2048_8192_v1 和 val_full_boundary_2048_8192_v1。权重在 compare/phys-liquid-runs/fluid10-bcd/B/train/epoch_50.pth，或内容相同的 B/test/best.pth。后者只读取权重文件。可用 --weld-root、--fluid-root 指定数据根目录。
- Git 上传仅包含代码。权重、数据集和旧实验结果需要在服务器上保留。初次生成原始预测需要 CUDA，缓存写完后释放 B，后续小模块训练和评估使用 CPU 多线程。
- 普通 PyTorch 后端可用。缺少 pointnet2_ops 时使用参考实现。首次缓存通过仓库内的锚定 FPS 函数运行，耗时可能高于本机使用专用采样库的短测。

## 训练和验证

- 以原先固定的 1/8 边界回缩、五步切向调整和二次曲面校正为初始输出。线性层使用 10 个局部几何特征，逐点预测 XYZ 三个回缩比例及切向、法向两个调整增益。邻域、主轴、几何位移提案和最近邻分配不参与求导。每帧都检查输入点保护和回缩后跨度。
- 默认 Adam 学习率 0.001，种子 42。训练目标为输入归一化坐标下的双向平方 CD 与三轴跨度均方误差之和，跨度项权重可用 --span-weight 修改。熔池 CD 将原有拟合面强弱置信度传播到双向配对，尺寸监督用整帧 8,192 点拟合面跨度近似，包含几何上下文点。流体采用参考网格跨度。MCFE 仅用于验证。
- 熔池 650 帧训练、81 帧验证，验证按帧等权。流体 6,247 帧训练、810 帧验证，验证按序列等权。每轮对比固定版和学习版共用的有效曲率测点，熔池为 4h、5h、8h，流体为 3h、5h、8h。三个指标越低越好。验证 CD 为各自单位球归一化后双向平方距离均值之和乘 1,000，尺寸为参考网格三轴跨度误差除以特征长度后的 RMSE 百分数。
- 单独记录第 0 轮固定版。第 1 至 20 轮预先按验证集 CD 最低选轮，平局取更早的轮次。即使所有学习版本都弱于固定版，也会保留最好的已训练权重。请查看同一行的 fixed_ 指标判断实际收益。

## 结果

默认路径为 compare/phys-liquid-runs/fluid18-refine-v1/ 下各自的 weld/ 或 fluid/。selection.json 给出验证结果和最佳轮次，epochs.csv 包含各轮及固定对照，best_val_frames.csv 是最佳轮次的逐帧比较。best.pth 仅保存最佳精修模块及元数据，last.pth 包含续训状态。回传分析时优先取上述三个 JSON/CSV 文件及 best.pth，无需回传 cache/。

~~~bash
cat compare/phys-liquid-runs/fluid18-refine-v1/weld/selection.json
tail -n 3 compare/phys-liquid-runs/fluid18-refine-v1/weld/epochs.csv
~~~
