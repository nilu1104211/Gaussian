# LiGAPU 4 倍训练与本机试跑

服务器训练、验证、测试和同步命令见 [服务器运行说明](SERVER.md)。本页下方的 `fluid25_ligapu.run` 只用于本机短测，服务器训练入口是 `bash fluid25_ligapu/start.sh`。

熔池与 Phys-Liquid 均通过小批量训练、保存和重载、单帧 4 倍及 16 倍推理。每套数据独立初始化，仅做 4 次 Adam 更新。试跑权重只用于检查流程，不代表正式精度。所有输出都在 [独立目录](../outputs/fluid25_ligapu/)，未加入原十网排名。

## 从项目根目录复跑

本机环境已就绪。在 PowerShell 中执行以下两条命令。第一条会重新生成适配副本并覆盖本目录对应的试跑结果，第二条复核已存结果和原模型。

```powershell
& 'D:\Anaconda\envs\pufm\python.exe' -B -X utf8 -u -m fluid25_ligapu.run
& 'D:\Anaconda\envs\pufm\python.exe' -B -X utf8 -u -m fluid25_ligapu.verify
```

单套数据可在第一条命令末尾加 `--domain weld` 或 `--domain fluid`。批量序列默认为 `--batches 2 8 2 8`。第二条命令会读取两套结果。

## 本机环境

| 环境 | Python | PyTorch | CUDA 运行时 | 用途 |
| --- | --- | --- | --- | --- |
| [作者说明](https://github.com/Sailkiki/LiGAPU) | 3.7.5 | 1.10.0 | 11.3 | 版本参考 |
| acvnet | 3.8.20 | 1.12.1 | 11.3 | 版本最接近，已验证可运行 CUDA 张量 |
| pufm | 3.9.23 | 2.5.1 | 12.4 | 实际试跑，已有 PointOps、einops、SciPy 和 scikit-learn |

在 RTX 4070 Laptop 8 GB 上复用了 pufm 已编译的算子。本机的 `outputs/fluid25_ligapu/deps` 提供 torch-geometric 2.6.1、torch-cluster、torch-scatter、torch-sparse 及缺少的 Python 依赖。原环境和上游仓库保持原样。以下命令仅用于本机重建缺失的依赖目录。[PyG 官方对应版本的安装包](https://data.pyg.org/whl/torch-2.5.1%2Bcu124.html)

```powershell
& 'D:\Anaconda\envs\pufm\python.exe' -B -m pip --isolated install --no-deps --only-binary=:all: --target outputs/fluid25_ligapu/deps -r fluid25_ligapu/requirements-pufm.txt
```

## 服务器空间有限时的复用方式

直接使用服务器现有的 scdata-v3，保留 Python 3.10、PyTorch 2.5.1+cu121、CUDA 和 SciPy。同步本目录后，在服务器项目根目录按需执行以下命令，不创建环境。三个 [Linux 官方扩展](https://data.pyg.org/whl/torch-2.5.1%2Bcu121.html) 解压文件约 99 MiB，[torch-geometric 2.6.1](https://pypi.org/project/torch-geometric/2.6.1/) 本体约 3.55 MiB。按 4 KiB 文件系统块和一组常用 Python 3.10 依赖版本估算，复用已有 NumPy 和 SciPy 后合计约 104 至 119 MiB。实际新增空间取决于服务器已有的附属依赖，估算未计安装临时文件。

```bash
cd ~/Gaussian
PY=/home/zk/anaconda3/envs/scdata-v3/bin/python
"$PY" -B -m pip --isolated install --no-cache-dir --no-deps --no-compile --require-hashes -r fluid25_ligapu/requirements-server.txt
"$PY" -B -m pip --isolated install --no-cache-dir --no-compile --only-binary=:all: torch-geometric==2.6.1
"$PY" -B -c 'import torch, torch_geometric, torch_cluster, torch_scatter, torch_sparse; print(torch.__version__, torch_geometric.__version__, torch_cluster.__version__, torch_scatter.__version__, torch_sparse.__version__)'
```

特征提取沿用作者的 FeatureExtractor.py，直接使用 torch_geometric.nn.knn_graph，保留原有 torch_scatter 和 torch_sparse 实现。已装好三个 CUDA 扩展时，只需执行第二条安装命令及最后的导入检查。

[加载器](runtime.py) 优先使用已安装的 pointops_cuda，在 Linux 上缺少该模块时直接查找 PUFM 编译好的 pufm_pointops.so。支持 TORCH_EXTENSIONS_DIR 和 torch 默认用户缓存。只检查并加载 KNN 和 FPS 所需的扩展，缺失时报告路径，不触发即时编译。原损失函数没有调用 chamfer_dist，副本已去掉它的导入和初始化，也不需要 EMD。原训练数据可继续复用，run.py 目前使用本机诊断数据路径。

本机额外验证时保留 PyG，屏蔽了 pointops_cuda、chamfer_3D 和 emd，将缓存路径定向到原有的 `tmp/pufm_cuda_check/build/pufm_pointops.pyd`。两域均通过训练、重载、两级推理和原模型核对。用户返回的服务器清单确认 pufm_pointops.so 文件仍在，扩展加载及训练仍需在 Linux 上实测。

## 保留的结构与改动

[论文公开摘要](https://www.sciencedirect.com/science/article/abs/pii/S0031320325007927)描述了双流门控卷积和高斯插值结合通道、空间注意力的 GCS。具体连接与超参数依据[作者仓库](https://github.com/Sailkiki/LiGAPU)。本目录包含用于运行的[源文件快照](upstream/)。没有取得论文实验对应的完整可执行版本及配套权重，无法确认每一个细节均与论文实验相同。

- 保留作者的 FeatureExtractor、3 个密集块、每块 3 层、每个 DeltaNetSample 的 3 层 DGAConv、标量和向量流、门控、注意力、三近邻高斯插值及 CSARegressor。没有增删可学习层。原模型文件可严格加载这份权重，共 1,013,237 个参数。
- 网络前向仅改一处。作者池化宽度为 `int(查询点数 / 批量 × 10 - 4)`，回归层却固定接收 316 通道。在查询点数 1,024、批量 8 时原公式给出 1,276，适配时直接取回归层首个卷积的输入宽度。仍然用原自适应最大池化，保留原特征转置与插值顺序。详见 [代码差异](../outputs/fluid25_ligapu/changes.diff)。
- 源文件快照已处理 utils.py 的 11 处冲突，前 10 处取 HEAD 一侧，最后一个未闭合的冲突取含 setattr 的实现。另清理 FeatureExtractor.py 注释中的冲突标记。[生成脚本](prepare.py) 在运行副本中跳过未调用的 geodesicFPS 导入。测试入口使用 LiGAPU，保留作者的 pcd_upsample 和 pcd_update。本机短测复用 pu1k_args 和 PUDataset，服务器复用 Fluid23 训练块和作者的数据增强。
- 每个训练点块从 256 点插值至 1,024 点。采用原始输入归一化、随机旋转和缩放、扰动查询点、16 邻域平均距离及 Smooth L1。取学习率 0.001、种子 42。推理沿用每级 10 次坐标梯度更新，4 倍后重新归一化再做一次 4 倍。

## 验证范围

| 数据 | 训练来源 | 推理帧 | 结果 |
| --- | --- | --- | --- |
| 熔池 | Fluid19 已制备的 5,200 个训练点块中取前 20 个 | new_0013 | [训练与推理记录](../outputs/fluid25_ligapu/weld/result.json) |
| Phys-Liquid | 本机 Fluid12 诊断集 fullbatch 的 264 个训练点块中取前 20 个 | F0003RL5S3R1_0001 | [训练与推理记录](../outputs/fluid25_ligapu/fluid/result.json) |

两套数据均验证了损失和已产生梯度的有限性、双流及注意力梯度信号、参数更新、权重严格重载。推理只读取已有 16 倍实验中第一帧的 512 点输入，未参与训练或选权重。两级输出分别有 2,048 和 8,192 个不同的有限坐标点。每套目录下的 `diagnostic.npz` 包含 x、x4、x16。批量 8 训练时 PyTorch 峰值分配约 3.42 GiB，第二级推理约 1.41 GiB，不含驱动和分配器保留的显存。

**原模型核对**　[对照脚本](verify.py) 让未改的 ligapu.py 和适配版共享同一组真实熔池特征与权重。在批量 32、查询点数 1,024 时，回归输出最大绝对差为 0。批量 2、查询点数 64 时还检查了查询坐标梯度。见 [原模型对照](../outputs/fluid25_ligapu/verification.json) 和 [本机环境与小批量核对](../outputs/fluid25_ligapu/environment.json)。

**保留的上游问题**　反向传播后有 134,496 个参数的梯度为 None，占 13.27%。其中 19,296 个来自未被点卷积使用的 conv_bottle，另 115,200 个来自每组最后一层没有传向输出的向量注意力和门控。原始模型与适配版的未连通参数名称完全相同，前两层向量分支仍有梯度。此统计只计算 grad 为 None 的参数。为保持原结构，没有自行加入额外特征连接。详见 [参数清单](../outputs/fluid25_ligapu/weld/unused.json)。
