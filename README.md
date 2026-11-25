# 手机视觉惯性融合与 3DGS 室内重建

本项目为多模态传感技术课程设计。以普通 Android 手机（Redmi K70）为多模态传感器平台，采集室内图像和 IMU（加速度计、陀螺仪）数据。系统通过 ORB-SLAM3 进行视觉定位，并将位姿与图像输入 3D Gaussian Splatting（3DGS）进行离线高质量三维场景重建。

## 📌 项目状态与已知限制

- **纯视觉 SLAM（Monocular）**：✅ 已跑通。成功输出相机轨迹（541 个有效位姿）和稀疏点云。
- **视觉惯性 SLAM（Monocular-Inertial）**：❌ 暂未跑通。由于手机相机-IMU 硬件外参未通过专业工具（如 Kalibr）标定，初始化阶段反复报错 `scale too small` / `Not enough motion`，无法收敛。
- **3DGS 三维重建**：⏳ 待进行。当前进度正准备将纯视觉轨迹转换为 COLMAP 格式并送入 3DGS 训练。
*(注：数据检查已确认运动激励、时间戳对齐、IMU 数据本身均正常，惯性融合失败纯属外参未标定导致。)*

## 📂 目录结构

```text
multimodal_project/
├── configs/          # ORB-SLAM3 的 yaml 配置文件
├── docs/             # 实验记录、进度文档、报告素材
├── scripts/          # Python 预处理脚本
│   ├── extract_frames.py          # 视频抽帧并降采样
│   ├── prepare_orbslam3_input.py  # 合并 accel/gyro，时间戳转换
│   └── prepare_euroc_format.py    # 转换为 EuRoC 标准目录结构
├── visualization/    # 结果可视化代码（待开发）
└── README.md
