# 多模态室内三维重建系统

<!-- PROJECT_SHOWCASE -->

## 项目成果展示

本项目使用 Redmi K70 实拍室内视频开展三维重建实验，并通过 COLMAP 与 3D Gaussian Splatting 完成场景重建。

### 1. 三维重建场景

<p align="center">
  <img src="results/preview/phone_3dgs_3dview.png" width="95%" alt="Redmi K70 室内场景 3DGS 三维重建结果">
</p>

<p align="center"><em>基于手机实拍数据生成的 3D Gaussian Splatting 场景，在 SuperSplat 中可视化。</em></p>

### 2. 真实图像与训练视角渲染对比

<table>
  <tr>
    <td align="center"><b>真实参考图像</b></td>
    <td align="center"><b>3DGS 渲染结果</b></td>
  </tr>
  <tr>
    <td><img src="results/preview/phone_reference.png" width="100%" alt="真实参考图像"></td>
    <td><img src="results/preview/phone_3dgs_final.png" width="100%" alt="15000 次迭代后的 3DGS 渲染结果"></td>
  </tr>
</table>

### 3. 手机实拍数据采集

<p align="center">
  <img src="results/test_02_contact_sheet_20261210.jpg" width="95%" alt="手机实拍室内场景图像采样总览">
</p>

### 4. Redmi K70 实验指标

| 实验项目 | 实验结果 |
|---|---:|
| 输入图像 | 761 张 |
| COLMAP 注册图像 | 761 张 |
| 稀疏点云 | 19,060 点 |
| 平均重投影误差 | 约 1.20 px |
| 稠密点云 | 3,018,238 点 |
| 3DGS 训练迭代 | 15,000 次 |
| Gaussian 数量 | 2,404,629 |

---

## 基于 COLMAP 与 3D Gaussian Splatting 的室内场景重建

## 1. 项目简介

本项目设计并实现了一套面向室内场景的三维重建系统。系统以普通视频为主要输入，结合相机标定参数，利用 COLMAP 完成相机位姿估计、稀疏重建和稠密重建，再通过 3D Gaussian Splatting（3DGS）训练生成具有真实感的三维场景表示，最终导出标准 PLY 模型文件。

项目采用模块化设计，将视频预处理、相机位姿估计、稠密点云重建、Gaussian Splatting 训练和模型导出整合为自动化处理流程。用户只需将待重建视频放入指定目录，运行启动脚本，即可自动执行完整重建任务。

**项目主要特点：**
- 视频驱动：以普通 RGB 视频作为场景重建输入。
- 相机标定：支持通过相机配置文件提供内参和图像尺寸。
- 稀疏与稠密重建：基于 COLMAP 获取相机位姿和场景几何信息。
- Gaussian Splatting：利用 3DGS 实现高质量场景表示与渲染。
- 自动化处理：通过 Windows 批处理脚本串联完整处理流程。
- 标准化输出：生成可供三维可视化工具加载的 PLY 文件。

## 2. 系统总体架构

系统主要由五个功能模块组成：

| 模块 | 主要功能 | 核心技术 |
|---|---|---|
| 视频预处理 | 视频抽帧、图像缩放、生成数据清单 | FFmpeg |
| 相机位姿估计 | 特征提取、特征匹配、相机位姿求解 | COLMAP |
| 稠密场景重建 | 图像去畸变、深度估计、点云融合 | COLMAP MVS |
| 三维场景训练 | Gaussian 初始化、迭代优化、场景渲染 | 3D Gaussian Splatting |
| 模型导出 | 参数整理、PLY 文件生成与校验 | Python、NumPy |

### 系统处理流程

```text
             输入室内场景视频
                    |
                    v
              视频预处理
          抽帧、图像尺寸调整
                    |
                    v
             COLMAP 特征提取
                    |
                    v
             特征匹配与位姿估计
                    |
                    v
              稀疏三维重建
                    |
                    v
             图像去畸变处理
                    |
                    v
              稠密深度估计
                    |
                    v
              稠密点云融合
                    |
                    v
          3D Gaussian Splatting
               迭代训练
                    |
                    v
             Gaussian 参数导出
                    |
                    v
             标准 PLY 三维模型
```

## 3. 项目目录结构

```text
3DGS_Project/
│
├── configs/                    # 相机参数配置
│   └── redmi_k70.json
│
├── docs/                       # 项目文档与实验记录
│   ├── TUM实验记录.txt
│   └── 进度记录.md
│
├── input/                      # 输入视频目录
│
├── output/                     # 自动化重建结果
│
├── output_test02/              # 手机真实场景实验成果
│   ├── checkpoint_15000.pt
│   └── scene_test02_15000.ply
│
├── output_tum/                 # TUM 数据集实验成果
│   ├── checkpoint_15000.pt
│   ├── scene_tum_15000.ply
│   ├── scene_tum_15000_corrected.ply
│   ├── scene_tum_15000_fixed.ply
│   └── scene_tum_15000_filtered_01.ply
│
├── pipeline/                   # 核心处理程序
│   ├── extract_frames.py       # 视频抽帧
│   ├── reconstruct.py          # COLMAP 重建
│   ├── train_3dgs.py           # 3DGS 训练
│   └── export_ply.py           # PLY 模型导出
│
├── results/                    # 实验可视化结果
│   └── preview/
│
├── TUM_freiburg3_test/          # TUM 测试数据及重建结果
│
├── validation/                 # 流程验证记录
│
├── start.bat                   # Windows 一键启动入口
├── README.md                   # 项目说明
└── .gitignore                  # Git 文件管理规则
```

## 4. 核心技术与实现

### 4.1 视频预处理

系统使用 FFmpeg 对输入视频进行解码和抽帧，根据相机配置文件确定图像分辨率及采样频率。

主要处理内容：
- 读取 MP4 视频。
- 按指定采样频率提取视频帧。
- 根据相机配置调整图像尺寸。
- 生成图像序列和抽帧信息清单。

核心程序：`pipeline/extract_frames.py`

### 4.2 COLMAP 相机位姿估计与三维重建

使用 COLMAP 完成从二维图像到三维场景几何信息的恢复。

主要步骤：
1. 提取图像局部特征。
2. 对图像进行序列特征匹配。
3. 通过增量式 SfM 求解相机位姿。
4. 生成稀疏三维点云。
5. 对图像进行去畸变处理。
6. 通过多视图立体视觉估计深度图。
7. 融合深度信息，生成稠密点云。

核心程序：`pipeline/reconstruct.py`

### 4.3 3D Gaussian Splatting 场景训练

系统采用 3D Gaussian Splatting 对场景进行显式表示。通过 COLMAP 提供的相机位姿和稀疏点云初始化 Gaussian 参数，并使用多视角图像进行迭代优化。

主要训练参数：

| 参数 | 设置 |
|---|---:|
| 训练迭代次数 | 15000 |
| 图像缩放比例 | 0.5 |
| 球谐函数阶数 | 3 |
| 训练框架 | PyTorch |
| Gaussian 光栅化 | gsplat |
| GPU 加速 | CUDA |

训练过程中对 Gaussian 的位置、尺度、旋转、不透明度和颜色参数进行优化，获得场景的三维表示。

核心程序：`pipeline/train_3dgs.py`

### 4.4 PLY 模型导出

训练结束后，系统将 checkpoint 中的 Gaussian 参数转换为标准 PLY 文件，保存 Gaussian 的空间位置、颜色、尺度、旋转及不透明度等属性。

核心程序：`pipeline/export_ply.py`

导出的 PLY 文件可用于支持 3D Gaussian Splatting 格式的三维查看工具进行加载和可视化。

## 5. 实验与结果

项目使用手机真实室内场景数据和 TUM Freiburg3 公开数据集开展实验，验证系统在不同数据来源下的三维重建与场景表示能力。

### 5.1 手机真实场景实验

实验数据由 Redmi K70 手机采集，使用 Open Camera Sensors 记录视频及传感器数据，并完成相机标定。

| 实验项目 | 实验结果 |
|---|---:|
| 原始视频分辨率 | 1080 × 1920 |
| 重建图像数量 | 761 |
| 重建图像分辨率 | 540 × 960 |
| 注册图像数量 | 761 |
| COLMAP 稀疏点云数量 | 19060 |
| 平均重投影误差 | 约 1.20 px |
| COLMAP 稠密点云数量 | 3018238 |
| 3DGS 训练迭代次数 | 15000 |
| 最终 Gaussian 数量 | 2404629 |

主要成果文件：

- `output_test02/checkpoint_15000.pt`
- `output_test02/scene_test02_15000.ply`

### 5.2 TUM 公开数据集实验

采用 TUM Freiburg3 Long Office Household 数据开展对比实验，对公开数据集进行图像处理、相机位姿估计、稠密重建和 3DGS 训练。

| 实验项目 | 实验结果 |
|---|---:|
| 输入图像数量 | 647 |
| COLMAP 稀疏点云数量 | 57562 |
| 稠密点云数量 | 2967070 |
| 3DGS 训练迭代次数 | 15000 |
| Gaussian 数量 | 826427 |

主要成果文件：

- `output_tum/checkpoint_15000.pt`
- `output_tum/scene_tum_15000.ply`
- `output_tum/scene_tum_15000_corrected.ply`
- `output_tum/scene_tum_15000_filtered_01.ply`

### 5.3 实验成果

项目形成了从视频输入、相机位姿估计、稠密点云重建到 Gaussian 场景训练和模型导出的完整处理链路，并在手机采集数据和公开数据集上完成实验。

## 6. 运行环境

项目采用 Windows 平台开发与运行。

| 环境 | 版本或配置 |
|---|---|
| 操作系统 | Windows 11 |
| Python | 3.12 |
| PyTorch | 2.12.1 + CUDA 13.2 |
| CUDA Toolkit | 13.2 |
| gsplat | 1.5.3 |
| COLMAP | 3.11.1 |
| GPU | NVIDIA GeForce RTX 4070 Laptop GPU |
| 编译工具 | Visual Studio Build Tools |
| 视频处理 | imageio-ffmpeg |

项目使用独立 Python 虚拟环境管理依赖，GPU 训练通过 CUDA 加速。

## 7. 一键运行方法

### 第一步：准备输入视频

将需要重建的 MP4 视频放入项目根目录下的 `input` 文件夹。

```text
3DGS_Project/
└── input/
    └── indoor_scene.mp4
```

每次运行放入一个 MP4 文件。

### 第二步：检查相机配置

相机参数配置文件位于：

```text
configs/redmi_k70.json
```

对于使用 Redmi K70 采集的视频，可使用项目提供的相机配置。使用其他相机时，应根据对应相机的标定结果更新配置参数。

### 第三步：启动系统

双击项目根目录下的：

```text
start.bat
```

系统将自动执行：
1. 初始化 Python、Visual Studio 和 CUDA 环境。
2. 检查 gsplat CUDA 扩展。
3. 调用 COLMAP 完成稀疏及稠密重建。
4. 调用 3DGS 训练程序进行场景优化。
5. 导出标准 PLY 三维模型。

### 第四步：查看重建结果

任务完成后，结果保存在：

```text
output/
└── 视频名称_运行时间/
    ├── reconstruction/
    │   ├── frames/
    │   └── dense/
    │       └── fused.ply
    │
    ├── training/
    │   └── checkpoint_15000.pt
    │
    └── scene_15000.ply
```

其中：
- `scene_15000.ply`：最终 3D Gaussian Splatting 模型。
- `fused.ply`：COLMAP 稠密点云。
- `checkpoint_15000.pt`：3DGS 训练检查点。

可将 PLY 文件导入兼容的三维可视化工具查看场景。

## 8. 项目特色与总结

本项目围绕室内场景三维重建任务，完成了多阶段算法整合与自动化系统设计。

主要特色如下：

1. **完整的三维重建流程**：将视频预处理、SfM、MVS 和 3DGS 整合为统一处理链路。
2. **真实数据与公开数据结合**：使用手机采集的室内场景数据和 TUM 公开数据集开展实验。
3. **GPU 加速训练**：利用 PyTorch、CUDA 和 gsplat 完成 Gaussian 场景优化。
4. **模块化程序设计**：将抽帧、重建、训练、导出拆分为独立模块，便于维护与扩展。
5. **自动化运行**：通过 Windows 批处理入口简化操作流程，降低使用门槛。
6. **标准化成果输出**：同时保留训练检查点、稠密点云和 Gaussian PLY 模型，便于实验分析与结果展示。

项目实现了从普通视频输入到三维场景模型输出的自动化处理，为室内场景数字化、三维可视化和多视角场景重建提供了一套可运行的技术方案。

---

**项目名称：** 多模态室内三维重建系统

**核心技术：** COLMAP、3D Gaussian Splatting、PyTorch、CUDA、gsplat

**运行平台：** Windows 11

**项目类型：** 多模态传感技术课程设计