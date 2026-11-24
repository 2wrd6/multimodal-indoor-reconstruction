#!/usr/bin/env python3
"""
从 Open Camera Sensors 录制的 mp4 抽帧，按 imu_timestamps.csv 命名，
降采样到 960x540，生成 ORB-SLAM3 图像列表。
用法: python extract_frames.py <test_01_dir> <output_dir>
"""
import sys, os
import cv2

def main(raw_dir, out_dir):
    video_path = None
    ts_path = None
    for f in os.listdir(raw_dir):
        if f.endswith('.mp4'):
            video_path = os.path.join(raw_dir, f)
        if f.endswith('_imu_timestamps.csv'):
            ts_path = os.path.join(raw_dir, f)
    assert video_path and ts_path, "未找到 mp4 或 imu_timestamps.csv"

    with open(ts_path) as fh:
        timestamps_ns = [int(line.strip()) for line in fh if line.strip()]
    print(f"图像时间戳数量: {len(timestamps_ns)}")

    img_dir = os.path.join(out_dir, 'images')
    os.makedirs(img_dir, exist_ok=True)

    cap = cv2.VideoCapture(video_path)
    total = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    fps = cap.get(cv2.CAP_PROP_FPS)
    print(f"视频总帧数: {total}, 帧率: {fps:.2f}")

    if total != len(timestamps_ns):
        print(f"警告: 视频帧数 {total} 与时间戳数 {len(timestamps_ns)} 不一致")

    idx = 0
    list_lines = []
    while True:
        ret, frame = cap.read()
        if not ret or idx >= len(timestamps_ns):
            break
        frame_small = cv2.resize(frame, (960, 540), interpolation=cv2.INTER_AREA)
        ts_ns = timestamps_ns[idx]
        fname = f"{ts_ns}.png"
        fpath = os.path.join(img_dir, fname)
        cv2.imwrite(fpath, frame_small)
        ts_sec = ts_ns / 1e9
        list_lines.append(f"{ts_sec:.6f} {fpath}")
        idx += 1
    cap.release()

    list_path = os.path.join(out_dir, 'image_list.txt')
    with open(list_path, 'w') as fh:
        fh.write('\n'.join(list_lines) + '\n')
    print(f"已抽帧 {idx} 张到 {img_dir}")
    print(f"图像列表: {list_path}")

if __name__ == '__main__':
    if len(sys.argv) != 3:
        print("用法: python extract_frames.py <test_01_dir> <output_dir>")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
