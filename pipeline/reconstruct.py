import argparse
import json
import logging
import subprocess
import sys
from pathlib import Path

import imageio_ffmpeg


def setup_logger(workspace):
    workspace.mkdir(parents=True, exist_ok=True)
    log_file = workspace / "reconstruction.log"

    logger = logging.getLogger("reconstruction")
    logger.setLevel(logging.INFO)
    logger.handlers.clear()

    formatter = logging.Formatter(
        "%(asctime)s [%(levelname)s] %(message)s"
    )

    fh = logging.FileHandler(log_file, encoding="utf-8")
    fh.setFormatter(formatter)
    sh = logging.StreamHandler(sys.stdout)
    sh.setFormatter(formatter)

    logger.addHandler(fh)
    logger.addHandler(sh)
    return logger


def run_command(command, logger, cwd=None):
    logger.info("执行命令: %s", subprocess.list2cmdline(command))

    result = subprocess.run(
        command,
        cwd=str(cwd) if cwd else None,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        encoding="utf-8",
        errors="replace"
    )

    if result.stdout:
        for line in result.stdout.splitlines():
            logger.info(line)

    if result.returncode != 0:
        raise RuntimeError(
            f"命令执行失败，退出代码: {result.returncode}"
        )


def run_colmap(colmap, subcommand, args, logger):
    command = [
        "cmd.exe", "/c", str(colmap),
        subcommand, *[str(x) for x in args]
    ]
    run_command(command, logger)


def main():
    parser = argparse.ArgumentParser(
        description="COLMAP indoor reconstruction pipeline"
    )
    parser.add_argument("--video", required=True)
    parser.add_argument("--camera", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--colmap", required=True)
    parser.add_argument("--fps", type=float, default=None)
    parser.add_argument("--max-image-size", type=int, default=1600)
    parser.add_argument("--overlap", type=int, default=10)
    args = parser.parse_args()

    video = Path(args.video).resolve()
    camera_file = Path(args.camera).resolve()
    output = Path(args.output).resolve()
    colmap = Path(args.colmap).resolve()

    if not video.is_file():
        raise FileNotFoundError(f"视频不存在: {video}")
    if not camera_file.is_file():
        raise FileNotFoundError(f"相机配置不存在: {camera_file}")
    if not colmap.is_file():
        raise FileNotFoundError(f"COLMAP 程序不存在: {colmap}")

    camera = json.loads(camera_file.read_text(encoding="utf-8-sig"))

    width = int(camera["width"])
    height = int(camera["height"])
    fps = float(args.fps or camera.get("extract_fps", 10))

    if camera["model"] != "FULL_OPENCV":
        raise ValueError("相机模型必须为 FULL_OPENCV")

    d = camera["distortion"]
    camera_params = ",".join(str(x) for x in [
        camera["fx"], camera["fy"],
        camera["cx"], camera["cy"],
        d["k1"], d["k2"], d["p1"], d["p2"],
        d["k3"], 0, 0, 0
    ])

    frames = output / "frames"
    sparse = output / "sparse"
    dense = output / "dense"
    database = output / "database.db"

    logger = setup_logger(output)
    logger.info("========== 室内三维重建开始 ==========")
    logger.info("视频: %s", video)
    logger.info("输出: %s", output)
    logger.info("相机: %s", camera["name"])
    logger.info("图像尺寸: %s x %s", width, height)
    logger.info("抽帧频率: %s FPS", fps)

    # 阶段1：视频抽帧
    if not frames.exists() or not any(frames.glob("*.png")):
        frames.mkdir(parents=True, exist_ok=True)
        ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

        command = [
            ffmpeg, "-hide_banner", "-loglevel", "warning",
            "-i", str(video),
            "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos",
            "-start_number", "1",
            str(frames / "%06d.png")
        ]
        run_command(command, logger)

    image_files = list(frames.glob("*.png"))
    if len(image_files) < 20:
        raise RuntimeError(f"有效图像数量过少: {len(image_files)}")
    logger.info("抽帧完成: %s 张图像", len(image_files))

    # 阶段2：特征提取
    if not database.exists():
        run_colmap(colmap, "feature_extractor", [
            "--database_path", database,
            "--image_path", frames,
            "--ImageReader.camera_model", "FULL_OPENCV",
            "--ImageReader.single_camera", "1",
            "--ImageReader.camera_params", camera_params,
            "--SiftExtraction.use_gpu", "1",
            "--SiftExtraction.max_image_size", str(args.max_image_size)
        ], logger)
    else:
        logger.info("数据库已存在，跳过特征提取")

    # 阶段3：连续帧匹配
    run_colmap(colmap, "sequential_matcher", [
        "--database_path", database,
        "--SiftMatching.use_gpu", "1",
        "--SequentialMatching.overlap", str(args.overlap),
        "--SequentialMatching.loop_detection", "1"
    ], logger)

    # 阶段4：稀疏重建
    sparse.mkdir(parents=True, exist_ok=True)
    sparse_model = sparse / "0"

    if not (
        (sparse_model / "cameras.bin").exists()
        and (sparse_model / "images.bin").exists()
        and (sparse_model / "points3D.bin").exists()
    ):
        run_colmap(colmap, "mapper", [
            "--database_path", database,
            "--image_path", frames,
            "--output_path", sparse,
            "--Mapper.multiple_models", "0",
            "--Mapper.ba_refine_focal_length", "1",
            "--Mapper.ba_refine_principal_point", "0",
            "--Mapper.ba_refine_extra_params", "1"
        ], logger)

    if not (sparse_model / "points3D.bin").exists():
        raise RuntimeError("稀疏重建未生成 sparse/0/points3D.bin")

    # 阶段5：去畸变
    if not (dense / "sparse" / "cameras.bin").exists():
        dense.mkdir(parents=True, exist_ok=True)
        run_colmap(colmap, "image_undistorter", [
            "--image_path", frames,
            "--input_path", sparse_model,
            "--output_path", dense,
            "--output_type", "COLMAP",
            "--max_image_size", str(args.max_image_size)
        ], logger)

    dense_model = dense / "sparse"
    dense_images = dense / "images"

    if not (dense_model / "images.bin").exists():
        raise RuntimeError("去畸变后未找到 dense/sparse/images.bin")

    # 阶段6：PatchMatch 稠密深度估计
    depth_maps = dense / "stereo" / "depth_maps"
    if not depth_maps.exists() or not any(depth_maps.iterdir()):
        run_colmap(colmap, "patch_match_stereo", [
            "--workspace_path", dense,
            "--workspace_format", "COLMAP",
            "--PatchMatchStereo.geom_consistency", "1",
            "--PatchMatchStereo.max_image_size", str(args.max_image_size)
        ], logger)
    else:
        logger.info("深度图已存在，跳过 PatchMatch")

    # 阶段7：深度图融合
    fused = dense / "fused.ply"
    if not fused.exists():
        run_colmap(colmap, "stereo_fusion", [
            "--workspace_path", dense,
            "--workspace_format", "COLMAP",
            "--input_type", "geometric",
            "--output_type", "PLY",
            "--output_path", fused
        ], logger)

    if not fused.exists():
        raise RuntimeError("点云融合未生成 fused.ply")

    logger.info("========== COLMAP 重建完成 ==========")
    logger.info("图像数量: %s", len(image_files))
    logger.info("稀疏模型: %s", sparse_model)
    logger.info("去畸变图像: %s", dense_images)
    logger.info("稠密点云: %s", fused)
    logger.info("点云大小: %.2f MB", fused.stat().st_size / 1024**2)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\n重建失败: {exc}", file=sys.stderr)
        sys.exit(1)
