import os
import shutil
import numpy as np

# ================= 路径配置 =================
# 轨迹文件
TRAJ_PATH = '/media/sf_ORB_SLAM3_Data/multimodal_project/dataset/test_02_visual/CameraTrajectory.txt'
# 原始图像目录 (761张)
IMG_SRC_DIR = '/media/sf_ORB_SLAM3_Data/multimodal_project/dataset/test_02_euroc/mav0/cam0/data'
# 输出目录 (打包给 Windows 3DGS 用的)
OUT_DIR = '/media/sf_ORB_SLAM3_Data/multimodal_project/gaussian_results/test_02_dataset'

# 相机内参 (你测试出来的 500)
FX, FY = 500.0, 500.0
CX, CY = 480.0, 270.0
W, H = 960, 540
# ============================================

def main():
    # 创建输出目录
    os.makedirs(os.path.join(OUT_DIR, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, 'sparse', '0'), exist_ok=True)

    # 读取轨迹
    poses = {}
    with open(TRAJ_PATH, 'r') as f:
        for line in f:
            if not line.strip(): continue
            parts = line.strip().split()
            ts = int(float(parts[0]))
            t = np.array([float(parts[1]), float(parts[2]), float(parts[3])])
            q = np.array([float(parts[4]), float(parts[5]), float(parts[6]), float(parts[7])]) # qx qy qz qw
            poses[ts] = (t, q)

    # 为了适应 8GB 显存，进行抽帧（每 6 帧取 1 帧，约 100 张）
    all_ts = sorted(poses.keys())
    selected_ts = all_ts[::6] 
    
    # 写入 images.txt
    images_txt_path = os.path.join(OUT_DIR, 'sparse', '0', 'images.txt')
    with open(images_txt_path, 'w') as f:
        for i, ts in enumerate(selected_ts):
            t, q = poses[ts]
            img_name = f"{ts}.png"
            src_img = os.path.join(IMG_SRC_DIR, img_name)
            dst_img = os.path.join(OUT_DIR, 'images', img_name)
            
            if os.path.exists(src_img):
                shutil.copy2(src_img, dst_img)
                # COLMAP 格式: IMAGE_ID QW QX QY QZ TX TY TZ CAMERA_ID IMAGE_NAME
                # q 在 txt 中是 qx,qy,qz,qw，需要转成 qw, qx, qy, qz
                f.write(f"{i+1} {q[3]} {q[0]} {q[1]} {q[2]} {t[0]} {t[1]} {t[2]} 1 {img_name}\n")
                # images.txt 需要空行分隔点云数据，这里留空
                f.write("\n")

    # 写入 cameras.txt
    cameras_txt_path = os.path.join(OUT_DIR, 'sparse', '0', 'cameras.txt')
    with open(cameras_txt_path, 'w') as f:
        # CAMERA_ID MODEL WIDTH HEIGHT PARAMS
        f.write(f"1 PINHOLE {W} {H} {FX} {FY} {CX} {CY}\n")

    # 写入空的 points3D.txt (3DGS 训练初期不需要)
    open(os.path.join(OUT_DIR, 'sparse', '0', 'points3D.txt'), 'w').close()

    print(f"✅ 导出完成！共抽取了 {len(selected_ts)} 张图像。")
    print(f"📁 数据存放在: {OUT_DIR}")

if __name__ == '__main__':
    main()
