import os
import shutil
import numpy as np

# ================= 路径配置 =================

TRAJ_PATH = (
    '/media/sf_ORB_SLAM3_Data/multimodal_project/'
    'dataset/test_02_visual/CameraTrajectory.txt'
)

IMG_SRC_DIR = (
    '/media/sf_ORB_SLAM3_Data/multimodal_project/'
    'dataset/test_02_euroc/mav0/cam0/data'
)

# 独立测试目录，不覆盖原始数据
OUT_DIR = (
    '/media/sf_ORB_SLAM3_Data/multimodal_project/'
    'gaussian_results/test_02_dataset_pose_fixed'
)

# 相机内参
FX, FY = 500.0, 500.0
CX, CY = 480.0, 270.0
W, H = 960, 540

# ============================================


def quaternion_to_rotation(q):
    """输入 qx, qy, qz, qw，转换为旋转矩阵。"""
    x, y, z, w = q

    return np.array([
        [1 - 2*(y*y + z*z), 2*(x*y - z*w), 2*(x*z + y*w)],
        [2*(x*y + z*w), 1 - 2*(x*x + z*z), 2*(y*z - x*w)],
        [2*(x*z - y*w), 2*(y*z + x*w), 1 - 2*(x*x + y*y)]
    ])


def rotation_to_quaternion(R):
    """旋转矩阵转 COLMAP 顺序 qw, qx, qy, qz。"""
    trace = np.trace(R)

    if trace > 0:
        s = np.sqrt(trace + 1.0) * 2
        qw = 0.25 * s
        qx = (R[2, 1] - R[1, 2]) / s
        qy = (R[0, 2] - R[2, 0]) / s
        qz = (R[1, 0] - R[0, 1]) / s

    elif R[0, 0] > R[1, 1] and R[0, 0] > R[2, 2]:
        s = np.sqrt(1.0 + R[0, 0] - R[1, 1] - R[2, 2]) * 2
        qw = (R[2, 1] - R[1, 2]) / s
        qx = 0.25 * s
        qy = (R[0, 1] + R[1, 0]) / s
        qz = (R[0, 2] + R[2, 0]) / s

    elif R[1, 1] > R[2, 2]:
        s = np.sqrt(1.0 + R[1, 1] - R[0, 0] - R[2, 2]) * 2
        qw = (R[0, 2] - R[2, 0]) / s
        qx = (R[0, 1] + R[1, 0]) / s
        qy = 0.25 * s
        qz = (R[1, 2] + R[2, 1]) / s

    else:
        s = np.sqrt(1.0 + R[2, 2] - R[0, 0] - R[1, 1]) * 2
        qw = (R[1, 0] - R[0, 1]) / s
        qx = (R[0, 2] + R[2, 0]) / s
        qy = (R[1, 2] + R[2, 1]) / s
        qz = 0.25 * s

    q = np.array([qw, qx, qy, qz])
    return q / np.linalg.norm(q)


def main():
    os.makedirs(os.path.join(OUT_DIR, 'images'), exist_ok=True)
    os.makedirs(os.path.join(OUT_DIR, 'sparse', '0'), exist_ok=True)

    # 读取轨迹，按时间戳去重
    poses = {}

    with open(TRAJ_PATH, 'r') as f:
        for line in f:
            if not line.strip():
                continue

            parts = line.split()
            if len(parts) != 8:
                continue

            ts = int(float(parts[0]))
            t_wc = np.array([float(x) for x in parts[1:4]])
            q_wc = np.array([float(x) for x in parts[4:8]])

            poses[ts] = (t_wc, q_wc)

    all_ts = sorted(poses.keys())
    selected_ts = all_ts[::6]

    images_txt_path = os.path.join(
        OUT_DIR, 'sparse', '0', 'images.txt'
    )

    exported = []

    with open(images_txt_path, 'w') as f:
        for ts in selected_ts:
            t_wc, q_wc = poses[ts]

            # Twc -> Tcw
            R_wc = quaternion_to_rotation(q_wc)
            R_cw = R_wc.T
            t_cw = -R_cw @ t_wc

            q_cw = rotation_to_quaternion(R_cw)

            img_name = f"{ts}.png"
            src_img = os.path.join(IMG_SRC_DIR, img_name)
            dst_img = os.path.join(OUT_DIR, 'images', img_name)

            if not os.path.isfile(src_img):
                print(f"警告：图像不存在，跳过 {img_name}")
                continue

            shutil.copy2(src_img, dst_img)

            f.write(
                f"{len(exported)+1} "
                f"{q_cw[0]:.12f} {q_cw[1]:.12f} "
                f"{q_cw[2]:.12f} {q_cw[3]:.12f} "
                f"{t_cw[0]:.12f} {t_cw[1]:.12f} "
                f"{t_cw[2]:.12f} 1 {img_name}\n\n"
            )

            exported.append(ts)

    cameras_txt_path = os.path.join(
        OUT_DIR, 'sparse', '0', 'cameras.txt'
    )

    with open(cameras_txt_path, 'w') as f:
        f.write(
            f"1 PINHOLE {W} {H} "
            f"{FX} {FY} {CX} {CY}\n"
        )

    print("导出完成")
    print("唯一轨迹时间戳：", len(all_ts))
    print("计划抽取图像：", len(selected_ts))
    print("实际导出图像：", len(exported))
    print("输出目录：", OUT_DIR)
    print("注意：本脚本不生成 points3D.txt")


if __name__ == '__main__':
    main()
