# Phys-Liquid 官方预训练测试

## 在服务器生成训练集和验证集

使用 `D:/dkwork/Gaussian/compare/phys_liquid/sample_train_val.py` 对应的服务器入口 `/home/zk/Gaussian/compare/phys_liquid/sample_train_val.py`。数据根目录按用户已确认的位置设为 `/home/zk/fluid_resampling`。

该入口复用已上传的 `/home/zk/fluid_resampling/scripts/phys_liquid_audit/sample_full_boundary_test.py` 与 `/home/zk/fluid_resampling/scripts/phys_liquid_audit/audit_phys_liquid.py`，沿用完整边界 Poisson-disk GT、无放回抽取 Input 和 Input 决定的共同归一化变换。通过划分清单中的相对路径定位服务器 OBJ。

先将新入口文件同步到服务器，再在 Bash 中检查完整数据清单。

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3
python -c "import numpy, scipy, open3d; print(numpy.__version__, scipy.__version__, open3d.__version__)"
python -B compare/phys_liquid/sample_train_val.py \
  --data-root /home/zk/fluid_resampling/Phys-Liquid --plan
```

清单预期为训练集 80 条序列、6247 个非空帧，验证集 10 条序列、810 帧。训练集另外一个已标注空帧记录到 `excluded_frames.csv`。

后台串行处理 train、val，每套内部使用 4 个 CPU 进程。`--resume` 在首次运行时创建新输出，在重启时核验已完成样本并补齐其余样本。

```bash
cd /home/zk/Gaussian || exit 1
conda activate scdata-v3
mkdir -p /home/zk/fluid_resampling/processed
nohup env OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -B -u compare/phys_liquid/sample_train_val.py \
  --data-root /home/zk/fluid_resampling/Phys-Liquid \
  --workers 4 --resume \
  >> /home/zk/fluid_resampling/processed/train_val_sampling.log 2>&1 < /dev/null &
echo "PID=$!"
```

查看进度。

```bash
tail -n 40 -f /home/zk/fluid_resampling/processed/train_val_sampling.log
```

输出位置为 `/home/zk/fluid_resampling/processed/train_full_boundary_2048_8192_v1` 和 `/home/zk/fluid_resampling/processed/val_full_boundary_2048_8192_v1`。每套均有 `input_2048`、`gt_8192`、`pairs`、`gt_mesh`、`metadata`、采样清单、生成汇总和核验结果。NPZ 包含 Input、GT、独立 SCR 参考点、Input 在 GT 中的索引、中心、尺度及网格面片归属。

完成后检查两个 `generation_summary.json` 的 `full_split_complete` 为 `true`、`failed` 为 0，成功帧数分别为 6247 和 810。每个成功样本均经过 XYZ/NPZ 回读、Input 子集、共同归一化、三角面重心坐标归属及源文件哈希核验。

诊断小批运行可加 `--limit 2 --output-root /home/zk/fluid_resampling/processed/train_val_smoke_2048_8192_v1`。诊断输出会标记 `diagnostic_subset=true` 和 `full_split_complete=false`。续跑要求使用同一份代码、采样配置、数据和 NumPy/SciPy/Open3D 版本。

## 已有官方预训练测试

固定使用 PU-Gaussian、RepKPU（exp1）、Grad-PU 和 PU-CRN 的官方 PU1K 发布权重，仅推理，不微调。输入为既有测试集的完整液体边界点云：10 条序列、732 帧，2048→8192。

数据目录：`D:\dkwork\fluid_resampling\processed\test_full_boundary_2048_8192_v1`。

本轮结果目录：`D:\dkwork\Gaussian\compare\phys-liquid-runs\20261201_pu1k_official_v1`。

## 运行环境

使用 `D:\Anaconda\envs\pufm\python.exe`（Python 3.9、Torch 2.5.1/CUDA 12.4、NumPy 1.26.4、Open3D 0.18.0）。既有 pointops/Chamfer 扩展已验证，补装 Matplotlib 3.9.4；PU-CRN 的官方 pointnet2 扩展位于项目专用运行目录。

```powershell
cd D:\dkwork\Gaussian
# 已完成目录默认拒绝覆盖；断点续跑显式使用 -Resume。
powershell -ExecutionPolicy Bypass -File compare\phys_liquid\run_official.ps1 -Resume
```

指定模型可用 `-Models PU-Gaussian`。如需新一轮独立实验，直接调用 `infer_official.py --model 模型 --run 新目录`；默认目录和权重选择在脚本中明确固定。

## 评估

```powershell
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OPENBLAS_NUM_THREADS='1'
D:\Python\python.exe -u compare\phys_liquid\evaluate.py --workers 4
```

评估缓存必须与协议、代码哈希及预测哈希一致；协议变化时应选择新的 `--output` 目录。所有模型先恢复到共同 OBJ 坐标，使用每序列固定 L 无量纲化，禁止各自独立对齐/归一化。CD 为平方距离双向均值之和，HD 为欧氏双向最大值的最大值，P2M 为真实三角面欧氏距离均值。

MCFE 为探索性固定半径二次曲面拟合，同时报告 GT 自采样误差、公共有效邻域比例和高曲率区域误差。DRE 在缺少可靠容器位姿时记 N/A，另存名称明确的未对齐 OBJ 帧间变化区域诊断；RVE 按独立 GT 重建基线门槛判断，失败时记 N/A。

`geometry_metrics.py` 可直接运行解析/穷举检查。`check_runtime.py` 检查 CUDA 算子；PU-CRN 需要将 `compare/.physliquid-runtime/python` 加入 `PYTHONPATH`。`verify_official_sources.py` 保存官方来源快照；`rve_feasibility.py` 检查固定 GT 体积重建探针。`finish_report.py` 在全量推理、指标及来源核验完成后，生成报告、图像并检查原始 Mesh 和划分哈希。

## 读取结果

预测 XYZ/NPZ 与原始 Input/GT 保存坐标相同。每个 NPZ 的 `prediction` 为 `(8192,3)` float32。

```python
from pathlib import Path
import numpy as np

data = Path(r'D:\dkwork\fluid_resampling\processed\test_full_boundary_2048_8192_v1')
run = Path(r'D:\dkwork\Gaussian\compare\phys-liquid-runs\20261201_pu1k_official_v1')
relative = Path('F0003RL5S3R1/fluid_mesh_0041.npz')
prediction = np.load(run / 'PU-Gaussian/predictions' / relative)['prediction']
pair = np.load(data / 'pairs' / relative)
prediction_raw = prediction.astype(np.float64) * pair['scale'] + pair['center']
```

逐帧 CSV 包含 4×732 行；逐序列 CSV 和主表使用序列等权汇总。推理耗时来自此次运行，部分模型同时运行且包含首次 CUDA 预热，不能作为严格独占 GPU 速度比较。指标列名明确单位及公式，不能与其他独立归一化协议的数字直接比较。
