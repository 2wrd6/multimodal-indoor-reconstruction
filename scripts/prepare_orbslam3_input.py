#!/usr/bin/env python3
"""
合并 accel.csv 和 gyro.csv 为 ORB-SLAM3 IMU 格式 (t ax ay az gx gy gz)，
时间戳 ns -> 秒，按就近时间戳匹配（容差 1ms），丢弃无匹配行。
用法: python prepare_orbslam3_input.py <test_01_dir> <output_dir>
"""
import sys, os
import bisect

TOL_NS = 1_000_000  # 1 ms 容差

def load_csv(path):
    rows = []
    with open(path) as fh:
        for line in fh:
            line = line.strip()
            if not line:
                continue
            parts = line.split(',')
            x, y, z, t = float(parts[0]), float(parts[1]), float(parts[2]), int(parts[3])
            rows.append((t, x, y, z))
    return rows

def main(raw_dir, out_dir):
    accel_path = gyro_path = None
    for f in os.listdir(raw_dir):
        if f.endswith('accel.csv'):
            accel_path = os.path.join(raw_dir, f)
        if f.endswith('gyro.csv'):
            gyro_path = os.path.join(raw_dir, f)
    assert accel_path and gyro_path, "未找到 accel.csv 或 gyro.csv"

    accel = load_csv(accel_path)
    gyro = load_csv(gyro_path)
    print(f"accel 行数: {len(accel)}, gyro 行数: {len(gyro)}")

    gyro_ts = [g[0] for g in gyro]
    imu_lines = []
    dropped = 0
    for (ta, ax, ay, az) in accel:
        pos = bisect.bisect_left(gyro_ts, ta)
        best = None
        best_diff = None
        for p in (pos - 1, pos, pos + 1):
            if 0 <= p < len(gyro):
                diff = abs(gyro_ts[p] - ta)
                if best_diff is None or diff < best_diff:
                    best_diff = diff
                    best = p
        if best is None or best_diff > TOL_NS:
            dropped += 1
            continue
        _, gx, gy, gz = gyro[best]
        t_sec = ta / 1e9
        imu_lines.append(f"{t_sec:.9f} {ax:.6f} {ay:.6f} {az:.6f} {gx:.6f} {gy:.6f} {gz:.6f}")

    os.makedirs(out_dir, exist_ok=True)
    imu_path = os.path.join(out_dir, 'imu.txt')
    with open(imu_path, 'w') as fh:
        fh.write('\n'.join(imu_lines) + '\n')
    print(f"合并后 IMU 行数: {len(imu_lines)}, 丢弃(无匹配): {dropped}")
    print(f"IMU 文件: {imu_path}")

    if len(imu_lines) > 1:
        t0 = float(imu_lines[0].split()[0])
        t1 = float(imu_lines[-1].split()[0])
        freq = (len(imu_lines) - 1) / (t1 - t0)
        print(f"IMU 平均频率: {freq:.1f} Hz, 时长: {t1 - t0:.2f} s")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("用法: python prepare_orbslam3_input.py <test_01_dir> <output_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
