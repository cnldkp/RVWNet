# RVWNet

RVWNet 的 LiDAR 点云语义分割代码，基于 PyTorch、MMEngine 和 MMDetection3D，提供 SemanticKITTI 与 nuScenes 配置，以及小波模块、评测和可视化工具。

RVWNet 利用距离图像的观测结构和空间结构进行语义分割。原仓库 README 报告 SemanticKITTI 与 nuScenes 验证集的 mIoU 分别为 70.4 和 78.3；本次代码整理未重新复现这些指标，验证范围见 [验证记录](docs/VALIDATION.md)。

项目 Python 包统一为 `rvwnet`，主模型为 `RVWNet`，骨干为 `RVWNetBackbone`，解码头为 `RVWNetHead`。第三方算法名称和来源信息保持原样。

## 安装

详细步骤和已检查的环境见 [安装说明](docs/INSTALL.md)。CUDA、PyTorch、MMCV 和 torch-scatter 必须匹配；不能仅安装 `mmcv-lite`。

```bash
# 在已配置 PyTorch / CUDA / MMCV / torch-scatter 的环境中
python -m pip install -r requirements.txt
python -m pip install -e . --no-deps
python -m pip install pytest
```

默认小波配置不启用 Mamba 分支。可选 Mamba3 源码保留在 `third_party/mamba/`，安装要求单独见安装说明。

## 数据准备

数据集需自行申请和下载，仓库不包含数据、权重或预测。默认目录为 `data/semantickitti` 与 `data/nuscenes`；目录和自定义路径用法见 [数据说明](docs/DATASETS.md)。从仓库根目录运行：

```bash
python tools/create_semantickitti.py --out-dir data/semantickitti
python tools/create_nuscenes.py --root-path data/nuscenes --version v1.0
```

## 训练与评估

```bash
# SemanticKITTI：小波配置
python train.py configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  --work-dir work_dirs/rvwnet-semantickitti

# nuScenes：小波配置
python train.py configs/rvwnet/rvwnet-nuscenes-wavelet_seg.py \
  --work-dir work_dirs/rvwnet-nuscenes

# 替换为自己的权重路径
python test.py configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  checkpoints/rvwnet-semantickitti.pth

# 两张 GPU；其他 Runner 参数可继续追加
bash dist_train.sh configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py 2
bash dist_test.sh configs/rvwnet/rvwnet-semantickitti-wavelet_seg.py \
  checkpoints/rvwnet-semantickitti.pth 2
```

`rvwnet-*-wavelet_seg.py` 继承对应基础配置，启用 mask-aware 小波细化及各向异性小波上下文；`*-wavelet-allone_seg.py` 是全一占用掩码消融。Mamba 分支保持原始配置中的关闭状态；整理命名不代表已确认论文最终实验设置。默认从头训练，使用 `--resume` 或 `--cfg-options load_from=...` 显式加载已有权重。

## 工具与检查

```bash
python -m pytest tests -q
python tools/profile_model.py --help
python tools/evaluate_semantickitti_distance.py --help
python tools/visualize_semantickitti_frame.py --help
```

评测工具的默认预测目录对应本地导出约定，使用前需准备预测并按 `--help` 指定路径。GitHub Actions 执行代码语法检查与不依赖 CUDA 的评测测试；完整模型测试需要安装 OpenMMLab 及其算子。当前验证范围见 [验证记录](docs/VALIDATION.md)。

## 目录

```text
RVWNet/
├── rvwnet/              # 模型、数据集和变换
├── configs/             # 基础配置与 RVWNet 实验配置
├── tools/               # 数据转换、评测、可视化、恢复训练组件
├── tests/               # 模块与工具测试
├── third_party/mamba/   # 原样保留的可选第三方源码
├── requirements/        # 运行与开发依赖
├── docs/                # 安装、数据、命名迁移和验证说明
├── train.py / test.py   # 单卡入口
└── dist_*.sh            # 分布式入口
```

## 来源与许可

项目整理自已有研究工作区。基础模型与实现来源说明见 [THIRD_PARTY_NOTICES.md](THIRD_PARTY_NOTICES.md)。Mamba 保留其 Apache-2.0 许可证。原工作区未提供项目级许可证，本次没有替作者指定新许可证；公开上传不等于授予项目代码的开源再使用许可。

## 获取代码

仓库地址为 https://github.com/cnldkp/RVWNet，默认分支为 `master`。数据、权重、输出、凭据及本地迁移记录由 Git 忽略规则排除。

```bash
git clone https://github.com/cnldkp/RVWNet.git
cd RVWNet
```
