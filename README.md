# 基于手机多模态传感器的室内三维重建系统

## 1. 项目简介

本项目使用手机采集的单目视频和 IMU 数据，探索从数据预处理、ORB-SLAM3 视觉定位、COLMAP 数据转换到 3D Gaussian Splatting（3DGS）场景重建的完整技术流程。

项目主要包含两个部分：

- **视觉 SLAM 与数据处理（Ubuntu）**：视频抽帧、IMU 数据整理、ORB-SLAM3 运行、轨迹导出及 COLMAP 格式转换。
- **三维高斯重建（Windows）**：基于 COLMAP 稀疏重建结果训练 3DGS，导出 PLY 模型并保存渲染预览。

本项目是课程设计与实验验证项目。实验中存在的跟踪失败、视觉惯性融合未成功等问题均如实记录，不将未完成的功能描述为已实现。

## 2. 技术路线

```text
手机采集单目视频与 IMU
          |
          v
视频抽帧、图像缩放、IMU 数据整理
          |
          v
       ORB-SLAM3
          |
          v
相机轨迹导出与检查
          |
          v
COLMAP 格式转换与稀疏重建数据准备
          |
          v
3D Gaussian Splatting 训练
          |
          v
PLY 模型导出与渲染结果预览
```

## 3. 实验设备与环境

### 数据采集

- 手机：Redmi K70
- 采集软件：Open Camera Sensors
- 视频：1920 × 1080，约 30 FPS
- IMU：加速度计与陀螺仪数据，采样频率约 423.6 Hz
- 采集时关闭视频电子防抖（EIS）

### Ubuntu 实验环境

- Ubuntu 虚拟机
- ORB-SLAM3
- OpenCV
- Python 数据预处理脚本

### Windows 3DGS 环境

- NVIDIA GeForce RTX 4070 Laptop GPU（8 GB）
- Python 3.12.14
- PyTorch 2.12.1+cu132
- torchvision 0.27.1+cu132
- CUDA Toolkit 13.2.51
- gsplat 1.5.3
- Visual Studio Build Tools 18.10.2

以上为本次实验使用或记录的环境。其他设备运行时，可能需要根据显卡、CUDA 和依赖版本调整配置。

## 4. 仓库目录

```text
.
├── README.md
├── .gitignore
├── configs/
│   └── test_01.yaml
├── docs/
│   └── 进度记录.md
├── scripts/
│   ├── extract_frames.py
│   ├── prepare_euroc_format.py
│   ├── prepare_orbslam3_input.py
│   └── export_colmap.py
├── 3DGS_Project/
│   ├── train_3dgs.py
│   ├── train_3dgs_opt.py
│   └── export_ply_opt.py
└── results/
    └── preview/
        ├── render_step_1000.png
        ├── render_step_2000.png
        ├── render_step_3000.png
        └── target_step_3000.png
```

说明：

- `scripts/`：数据预处理和轨迹转换脚本。
- `configs/`：实验配置文件。
- `3DGS_Project/`：3DGS 训练与模型导出源码。
- `results/preview/`：少量训练过程及最终结果预览图。
- 原始视频、完整图像数据、IMU 数据、虚拟环境、训练权重和 PLY 大模型未纳入普通 Git 仓库。

## 5. 已完成的实验

### 5.1 数据采集与预处理

完成手机视频和 IMU 数据采集，并完成视频抽帧、图像缩放和数据格式整理。

已记录的数据规模：

- 预处理图像：761 帧
- 图像分辨率：960 × 540
- 视频帧率：约 30 FPS
- IMU 采样频率：约 423.6 Hz

### 5.2 ORB-SLAM3

完成单目视觉 SLAM 运行，并导出相机轨迹。

实验记录：

- `CameraTrajectory.txt`：631 行
- 唯一时间戳：541 个
- `KeyFrameTrajectory.txt`：158 行
- 日志中记录了 92 次 `Fail to track local map!`
- Atlas 中存在两个地图

需要注意：541 是唯一时间戳数量，不代表 541 个位姿全部有效。实验中存在跟踪失败和重复时间戳，因此轨迹仍有改进空间。

### 5.3 视觉惯性实验

完成视频与 IMU 数据准备及视觉惯性运行尝试，但本次实验未能成功完成稳定的视觉惯性融合。

相机与 IMU 外参采用近似配置，尚未完成专业标定。因此不能将本次实验描述为已经实现可靠的视觉惯性 SLAM。

### 5.4 COLMAP 数据转换

完成 ORB-SLAM3 相机轨迹到 COLMAP 相机位姿格式的转换脚本。

脚本包含：

- 轨迹时间戳去重与排序
- 按固定间隔抽取图像
- 相机位姿坐标变换
- 四元数格式转换
- 图像文件存在性检查
- 输出 `cameras.txt` 和 `images.txt`

位姿修正数据集 `test_02_dataset_pose_fixed` 包含 91 张图像，960 × 540。该脚本不生成 `points3D.txt`，因此它不是完整的 COLMAP 稀疏模型。

实际 3DGS 训练使用的是另行准备的 `colmap_work/triangulated` 稀疏模型，不能将两者混为一谈。

### 5.5 3D Gaussian Splatting

完成优化版 3DGS 训练程序运行，训练迭代次数为 3000。

已记录结果：

| 指标 | 实验结果 |
|---|---:|
| 训练迭代次数 | 3000 |
| 最终训练高斯数量 | 561,271 |
| PLY 导出高斯数量 | 561,270 |
| PLY 文件大小 | 约 132.75 MB |
| 初始训练 Loss | 约 0.4233 |
| 最终训练 Loss | 约 0.1214 |
| 训练过程最低 Loss | 约 0.0724 |

PLY 导出时过滤了一个尺度异常的高斯点。

训练损失由 L1 与 SSIM 损失组合构成。上述 Loss 是训练过程记录，不等同于独立测试集上的图像质量评价指标。本项目没有计算 PSNR、独立测试集 SSIM 等定量重建质量指标。

仓库中提供了部分渲染预览和目标图像，完整训练权重与 PLY 文件保留在本地。

## 6. 运行与复现说明

本仓库主要提供源代码、配置示例、实验记录和少量结果预览，并未包含完整原始数据及训练模型，因此不能仅通过克隆仓库直接复现全部实验。

建议按以下顺序准备：

1. 准备手机采集的视频和 IMU 数据。
2. 根据实际数据路径运行 `scripts/` 中的数据预处理脚本。
3. 安装并配置 ORB-SLAM3，准备相机和 IMU 参数。
4. 运行 ORB-SLAM3 并导出轨迹。
5. 根据实际图像目录和轨迹文件调整 `scripts/export_colmap.py` 中的路径及相机参数。
6. 准备完整 COLMAP 稀疏模型。
7. 检查并修改 `3DGS_Project/train_3dgs_opt.py` 中的数据集目录、模型目录和输出目录。
8. 配置兼容的 Python、PyTorch、CUDA 和 gsplat 环境后进行训练。
9. 根据训练输出路径调整 `3DGS_Project/export_ply_opt.py`，导出 PLY 模型。

注意：

- 当前部分脚本使用实验机器上的绝对路径，换用其他电脑时必须修改。
- `configs/test_01.yaml` 是仓库中的配置文件示例，不应直接认定为所有实验的实际运行配置。
- 实际测试使用的相机内参记录为 fx=500、fy=500、cx=480、cy=270，图像尺寸为 960 × 540。配置文件与实际运行配置可能存在差异，复现实验前应核对。
- 相机与 IMU 外参需要根据实际设备重新标定，不能直接将近似值作为通用参数。

## 7. 当前限制与后续改进

1. 改进 ORB-SLAM3 跟踪稳定性，分析跟踪失败原因。
2. 完成相机与 IMU 的准确外参标定，重新验证视觉惯性融合。
3. 完善 COLMAP 位姿与稀疏点云数据的一致性检查。
4. 将 3DGS 脚本中的绝对路径改为可配置路径。
5. 使用独立测试数据计算 PSNR、SSIM 等评价指标。
6. 在兼容的 3DGS 查看器中检查最终 PLY 模型，并补充可复现的可视化结果。

## 8. 文件与数据管理

为控制仓库体积，普通 Git 仓库不包含以下内容：

- 原始视频和完整数据集
- Python 虚拟环境
- CUDA、PyTorch 等安装包
- 训练权重文件
- 大型 PLY 模型
- 临时日志、缓存和备份文件

这些文件保留在实验设备本地。需要完整复现实验时，应另外准备原始数据、COLMAP 稀疏模型和训练依赖。

## 9. 项目状态

本项目已完成手机多模态传感器数据采集与预处理、单目视觉 SLAM 实验、EuRoC 格式转换脚本开发、COLMAP 数据准备、优化版 3DGS 训练及 PLY 三维模型导出等工作，初步实现了从数据采集到三维重建的完整处理流程。

目前，项目在视觉惯性融合、SLAM 轨迹稳定性以及三维重建定量评价等方面仍存在一定不足，后续可进一步优化传感器标定、轨迹质量和重建效果评价方法。

项目当前成果以仓库中的源代码、实验记录和实际重建预览图片为准。
