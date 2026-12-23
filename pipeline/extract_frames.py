from pathlib import Path
import argparse
import json
import subprocess
import sys

import imageio_ffmpeg


def main():
    parser = argparse.ArgumentParser(description="Extract frames from an MP4 video")
    parser.add_argument("--video", required=True, help="Input MP4 file")
    parser.add_argument("--output", required=True, help="Output image directory")
    parser.add_argument("--camera", required=True, help="Camera JSON configuration")
    parser.add_argument("--fps", type=float, default=None, help="Sampling FPS")
    args = parser.parse_args()

    video = Path(args.video).resolve()
    output = Path(args.output).resolve()
    camera_path = Path(args.camera).resolve()

    if not video.is_file():
        raise FileNotFoundError(f"Video not found: {video}")
    if not camera_path.is_file():
        raise FileNotFoundError(f"Camera config not found: {camera_path}")

    camera = json.loads(camera_path.read_text(encoding="utf-8-sig"))
    width = int(camera["width"])
    height = int(camera["height"])
    fps = float(args.fps or camera.get("extract_fps", 10))

    if fps <= 0:
        raise ValueError("FPS must be greater than zero")

    output.mkdir(parents=True, exist_ok=True)
    existing = list(output.glob("*.png"))
    if existing:
        raise FileExistsError(
            f"Output directory is not empty: {output}\n"
            "Use a new output directory; existing frames will not be overwritten."
        )

    ffmpeg = imageio_ffmpeg.get_ffmpeg_exe()

    command = [
        ffmpeg,
        "-hide_banner",
        "-loglevel", "warning",
        "-y",
        "-i", str(video),
        "-vf", f"fps={fps},scale={width}:{height}:flags=lanczos",
        "-start_number", "1",
        str(output / "%06d.png"),
    ]

    print("=" * 60)
    print("Video:", video)
    print("Camera:", camera.get("name", "Unknown"))
    print(f"Output resolution: {width}x{height}")
    print(f"Sampling rate: {fps} FPS")
    print("Starting FFmpeg...")
    print("=" * 60)

    subprocess.run(command, check=True)

    frames = sorted(output.glob("*.png"))
    if not frames:
        raise RuntimeError("No frames were extracted.")

    manifest = {
        "source_video": str(video),
        "camera_config": str(camera_path),
        "camera_name": camera.get("name", "Unknown"),
        "width": width,
        "height": height,
        "fps": fps,
        "frame_count": len(frames),
        "first_frame": frames[0].name,
        "last_frame": frames[-1].name,
    }

    manifest_path = output.parent / "extract_manifest.json"
    manifest_path.write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    print("\nExtraction completed.")
    print("Frames:", len(frames))
    print("Directory:", output)
    print("Manifest:", manifest_path)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        print(f"\nERROR: {exc}", file=sys.stderr)
        sys.exit(1)
