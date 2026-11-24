#!/usr/bin/env python3
"""
把 test_01 的 images/ + image_list.txt + imu.txt 转成 ORB-SLAM3 mono_inertial_euroc
所需的 EuRoC 目录结构。

输出:
  <out_dir>/mav0/cam0/data/     715 张 <ns>.png
  <out_dir>/mav0/imu0/data.csv  timestamp_ns, gx, gy, gz, ax, ay, az
  <out_dir>/../<name>_times.txt 715 行纳秒时间戳（一列）

用法: python prepare_euroc_format.py <dataset_dir> <raw_dir> <out_dir>
  例: python prepare_euroc_format.py \
        /media/sf_.../dataset/test_01 \
        /media/sf_.../raw_data/test_01 \
        /media/sf_.../dataset/test_01_euroc
"""
import sys, os, shutil

def main(dataset_dir, raw_dir, out_dir):
    img_src = os.path.join(dataset_dir, 'images')
    imu_txt = os.path.join(dataset_dir, 'imu.txt')
    assert os.path.isdir(img_src), f"缺 images/: {img_src}"
    assert os.path.isfile(imu_txt), f"缺 imu.txt: {imu_txt}"

    cam_data = os.path.join(out_dir, 'mav0', 'cam0', 'data')
    imu_dir = os.path.join(out_dir, 'mav0', 'imu0')
    os.makedirs(cam_data, exist_ok=True)
    os.makedirs(imu_dir, exist_ok=True)

    # 1) 复制图像（<ns>.png 命名已符合 EuRoC）
    pngs = sorted([f for f in os.listdir(img_src) if f.endswith('.png')])
    print(f"图像数量: {len(pngs)}")
    for f in pngs:
        shutil.copy2(os.path.join(img_src, f), os.path.join(cam_data, f))
    print(f"已复制到 {cam_data}")

    # 2) 时间戳文件：从 png 文件名提取 ns（排序后一列）
    times = [int(f[:-4]) for f in pngs]
    times_sorted = sorted(times)
    times_out = os.path.join(os.path.dirname(out_dir.rstrip('/')),
                             os.path.basename(out_dir.rstrip('/')) + '_times.txt')
    with open(times_out, 'w') as fh:
        for t in times_sorted:
            fh.write(f"{t}\n")
    print(f"时间戳文件: {times_out} ({len(times_sorted)} 行)")

    # 3) IMU：imu.txt (t秒 ax ay az gx gy gz) -> EuRoC (ns, gx, gy, gz, ax, ay, az)
    #    时间用 round(t*1e9) 还原纳秒
    imu_out = os.path.join(imu_dir, 'data.csv')
    n = 0
    with open(imu_txt) as fin, open(imu_out, 'w') as fout:
        fout.write("#timestamp [ns],w_RS_S_x [rad s^-1],w_RS_S_y [rad s^-1],w_RS_S_z [rad s^-1],"
                   "a_RS_S_x [m s^-2],a_RS_S_y [m s^-2],a_RS_S_z [m s^-2]\n")
        for line in fin:
            line = line.strip()
            if not line:
                continue
            parts = line.split()
            t_sec = float(parts[0])
            ax, ay, az, gx, gy, gz = map(float, parts[1:7])
            t_ns = int(round(t_sec * 1e9))
            fout.write(f"{t_ns},{gx:.6f},{gy:.6f},{gz:.6f},{ax:.6f},{ay:.6f},{az:.6f}\n")
            n += 1
    print(f"IMU 文件: {imu_out} ({n} 行)")

if __name__ == '__main__':
    if len(sys.argv) != 4:
        print("用法: python prepare_euroc_format.py <dataset_dir> <raw_dir> <out_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2], sys.argv[3])
