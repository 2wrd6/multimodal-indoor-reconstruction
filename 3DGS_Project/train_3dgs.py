from pathlib import Path
import math
import random
import struct
import time

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from gsplat import rasterization


# -------------------- 路径与训练配置 --------------------
PROJECT_DIR = Path(r"D:\ORB_SLAM3_Data\3DGS_Project")
DATASET_DIR = Path(
    r"D:\ORB_SLAM3_Data\multimodal_project\gaussian_results\test_02_dataset_pose_fixed"
)
MODEL_DIR = Path(
    r"D:\ORB_SLAM3_Data\multimodal_project\gaussian_results\colmap_work\triangulated"
)
OUTPUT_DIR = PROJECT_DIR / "output"

IMAGE_SCALE = 0.5          # 960x540 -> 480x270，先降低显存占用
ITERATIONS = 100           # 首轮验证训练
LEARNING_RATE = 0.001
RANDOM_SEED = 42
NEAR_PLANE = 0.01
FAR_PLANE = 100.0

DEVICE = "cuda"


def read_cameras_binary(path):
    data = Path(path).read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    cameras = {}

    model_param_counts = {
        0: 3,   # SIMPLE_PINHOLE
        1: 4,   # PINHOLE
        2: 4,   # SIMPLE_RADIAL
        3: 5,   # RADIAL
        4: 8,   # OPENCV
        5: 8,   # OPENCV_FISHEYE
        6: 12,  # FULL_OPENCV
        7: 5,   # FOV
        8: 4,   # SIMPLE_RADIAL_FISHEYE
        9: 5,   # RADIAL_FISHEYE
        10: 12, # THIN_PRISM_FISHEYE
    }

    for _ in range(count):
        camera_id, model_id = struct.unpack_from("<ii", data, offset)
        offset += 8
        width, height = struct.unpack_from("<QQ", data, offset)
        offset += 16
        if model_id not in model_param_counts:
            raise ValueError(f"不支持的 COLMAP 相机模型 ID: {model_id}")
        n_params = model_param_counts[model_id]
        params = struct.unpack_from("<" + "d" * n_params, data, offset)
        offset += n_params * 8
        cameras[camera_id] = {
            "model_id": model_id,
            "width": width,
            "height": height,
            "params": params,
        }
    return cameras


def read_images_binary(path):
    data = Path(path).read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    images = {}

    for _ in range(count):
        image_id = struct.unpack_from("<i", data, offset)[0]
        offset += 4
        qvec = struct.unpack_from("<dddd", data, offset)
        offset += 32
        tvec = struct.unpack_from("<ddd", data, offset)
        offset += 24
        camera_id = struct.unpack_from("<i", data, offset)[0]
        offset += 4

        end = data.index(b"\x00", offset)
        name = data[offset:end].decode("utf-8")
        offset = end + 1

        n_points2d = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + n_points2d * 24

        images[name] = {
            "image_id": image_id,
            "qvec": qvec,
            "tvec": tvec,
            "camera_id": camera_id,
        }
    return images


def read_points3d_binary(path):
    data = Path(path).read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8

    xyz = np.empty((count, 3), dtype=np.float32)
    rgb = np.empty((count, 3), dtype=np.float32)

    for i in range(count):
        offset += 8  # point3D_id
        xyz[i] = struct.unpack_from("<ddd", data, offset)
        offset += 24
        rgb[i] = struct.unpack_from("<BBB", data, offset)
        offset += 3
        offset += 8  # reprojection error
        track_len = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + track_len * 8

    if offset != len(data):
        raise ValueError(f"points3D.bin 解析长度异常：{offset}/{len(data)}")
    return xyz, rgb / 255.0


def qvec_to_rotation(qvec):
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2 * (qy*qy + qz*qz), 2 * (qx*qy - qz*qw),     2 * (qx*qz + qy*qw)],
        [2 * (qx*qy + qz*qw),     1 - 2 * (qx*qx + qz*qz), 2 * (qy*qz - qx*qw)],
        [2 * (qx*qz - qy*qw),     2 * (qy*qz + qx*qw),     1 - 2 * (qx*qx + qy*qy)],
    ], dtype=np.float32)


def make_view_matrix(image_record):
    # COLMAP qvec/tvec 表示 world-to-camera，正好是 gsplat 所需 view matrix。
    rotation = qvec_to_rotation(image_record["qvec"])
    translation = np.asarray(image_record["tvec"], dtype=np.float32)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rotation
    view[:3, 3] = translation
    return view


def load_dataset():
    cameras = read_cameras_binary(MODEL_DIR / "cameras.bin")
    colmap_images = read_images_binary(MODEL_DIR / "images.bin")
    xyz, rgb = read_points3d_binary(MODEL_DIR / "points3D.bin")

    if len(cameras) != 1:
        raise ValueError(f"当前脚本预期 1 台相机，实际为 {len(cameras)} 台")
    camera = next(iter(cameras.values()))
    if camera["model_id"] != 1:
        raise ValueError("当前首版训练脚本仅支持 PINHOLE 相机模型")

    fx, fy, cx, cy = camera["params"]
    width, height = int(camera["width"]), int(camera["height"])
    out_w = int(round(width * IMAGE_SCALE))
    out_h = int(round(height * IMAGE_SCALE))

    image_records = []
    image_dir = DATASET_DIR / "images"
    disk_names = {p.name for p in image_dir.iterdir() if p.is_file()}
    model_names = set(colmap_images)
    if disk_names != model_names:
        raise ValueError(
            f"图片与 COLMAP 名称不一致：图片 {len(disk_names)}，模型 {len(model_names)}"
        )

    k = np.array([
        [fx * IMAGE_SCALE, 0, cx * IMAGE_SCALE],
        [0, fy * IMAGE_SCALE, cy * IMAGE_SCALE],
        [0, 0, 1],
    ], dtype=np.float32)

    for name in sorted(colmap_images):
        record = colmap_images[name]
        if record["camera_id"] not in cameras:
            raise ValueError(f"{name} 引用了不存在的相机 ID")
        image_path = image_dir / name
        with Image.open(image_path) as im:
            im = im.convert("RGB").resize((out_w, out_h), Image.Resampling.BILINEAR)
            image_np = np.asarray(im, dtype=np.float32) / 255.0

        image_records.append({
            "name": name,
            "image": torch.from_numpy(image_np).to(DEVICE),
            "viewmat": torch.from_numpy(make_view_matrix(record)).to(DEVICE),
            "K": torch.from_numpy(k.copy()).to(DEVICE),
        })

    return image_records, xyz, rgb, out_w, out_h


def ssim_loss(pred, target):
    # 简化版 SSIM，完全使用 PyTorch，不需要 torchmetrics。
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(x * x, 11, stride=1, padding=5) - mu_x * mu_x
    sigma_y = F.avg_pool2d(y * y, 11, stride=1, padding=5) - mu_y * mu_y
    sigma_xy = F.avg_pool2d(x * y, 11, stride=1, padding=5) - mu_x * mu_y
    c1 = 0.01 ** 2
    c2 = 0.03 ** 2
    ssim = ((2 * mu_x * mu_y + c1) * (2 * sigma_xy + c2)) / (
        (mu_x * mu_x + mu_y * mu_y + c1) *
        (sigma_x + sigma_y + c2) + 1e-8
    )
    return 1.0 - ssim.mean()


def save_preview(render, target, step):
    render_np = (render.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    target_np = (target.detach().clamp(0, 1).cpu().numpy() * 255).astype(np.uint8)
    Image.fromarray(render_np).save(OUTPUT_DIR / f"render_step_{step:04d}.png")
    Image.fromarray(target_np).save(OUTPUT_DIR / f"target_step_{step:04d}.png")


def main():
    random.seed(RANDOM_SEED)
    np.random.seed(RANDOM_SEED)
    torch.manual_seed(RANDOM_SEED)
    torch.cuda.manual_seed_all(RANDOM_SEED)

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，停止训练。")

    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("GPU：", torch.cuda.get_device_name(0))
    print("正在读取 COLMAP 数据和图像……")

    records, xyz_np, rgb_np, width, height = load_dataset()
    print(f"图像数量：{len(records)}")
    print(f"COLMAP 三维点数量：{len(xyz_np)}")
    print(f"训练分辨率：{width} x {height}")

    # 以 COLMAP 三维点初始化高斯中心与颜色。
    means = torch.nn.Parameter(torch.from_numpy(xyz_np).to(DEVICE))
    colors = torch.nn.Parameter(
        torch.from_numpy(rgb_np).to(DEVICE).clamp(0.02, 0.98)
    )
    quats = torch.nn.Parameter(
        torch.tensor([[1.0, 0.0, 0.0, 0.0]], device=DEVICE)
        .repeat(len(xyz_np), 1)
    )
    # 首轮采用保守的固定初始尺度，后续可再加入自适应尺度初始化。
    log_scales = torch.nn.Parameter(
        torch.full((len(xyz_np), 3), math.log(0.025), device=DEVICE)
    )
    opacity_logits = torch.nn.Parameter(
        torch.full((len(xyz_np),), math.log(0.1 / 0.9), device=DEVICE)
    )

    optimizer = torch.optim.Adam([
        {"params": [means], "lr": 1.6e-4},
        {"params": [colors], "lr": 2.5e-3},
        {"params": [quats], "lr": 1.0e-3},
        {"params": [log_scales], "lr": 5.0e-3},
        {"params": [opacity_logits], "lr": 5.0e-2},
    ])

    print("开始训练……")
    start = time.time()
    loss_history = []

    for step in range(1, ITERATIONS + 1):
        sample = random.choice(records)
        target = sample["image"].unsqueeze(0)
        viewmat = sample["viewmat"].unsqueeze(0)
        k = sample["K"].unsqueeze(0)

        optimizer.zero_grad(set_to_none=True)

        rendered, alpha, meta = rasterization(
            means=means,
            quats=F.normalize(quats, dim=-1),
            scales=torch.exp(log_scales).clamp(1e-4, 1.0),
            opacities=torch.sigmoid(opacity_logits),
            colors=colors.clamp(0.0, 1.0),
            viewmats=viewmat,
            Ks=k,
            width=width,
            height=height,
            near_plane=NEAR_PLANE,
            far_plane=FAR_PLANE,
            packed=True,
            sh_degree=None,
            rasterize_mode="antialiased",
        )

        loss_l1 = F.l1_loss(rendered, target)
        loss_ssim = ssim_loss(rendered, target)
        loss = 0.8 * loss_l1 + 0.2 * loss_ssim

        if not torch.isfinite(loss):
            raise RuntimeError(f"第 {step} 次迭代出现非有限 Loss，停止训练。")

        loss.backward()
        optimizer.step()
        loss_history.append(float(loss.detach().cpu()))

        if step == 1 or step % 10 == 0 or step == ITERATIONS:
            torch.cuda.synchronize()
            elapsed = time.time() - start
            print(
                f"迭代 {step:4d}/{ITERATIONS} | "
                f"Loss={loss.item():.6f} | "
                f"L1={loss_l1.item():.6f} | "
                f"SSIM_loss={loss_ssim.item():.6f} | "
                f"耗时={elapsed:.1f}s"
            )

        if step in (1, ITERATIONS):
            save_preview(rendered[0], target[0], step)

    checkpoint = {
        "means": means.detach().cpu(),
        "quats": F.normalize(quats.detach(), dim=-1).cpu(),
        "scales": torch.exp(log_scales.detach()).cpu(),
        "opacities": torch.sigmoid(opacity_logits.detach()).cpu(),
        "colors": colors.detach().clamp(0, 1).cpu(),
        "loss_history": loss_history,
        "image_scale": IMAGE_SCALE,
        "iterations": ITERATIONS,
    }
    checkpoint_path = OUTPUT_DIR / "checkpoint_100.pt"
    torch.save(checkpoint, checkpoint_path)

    print("\n首轮训练结束。")
    print("模型文件：", checkpoint_path)
    print("预览图：", OUTPUT_DIR / f"render_step_{ITERATIONS:04d}.png")
    print("最终 Loss：", loss_history[-1])
    print("显存峰值：", round(torch.cuda.max_memory_allocated() / 1024**3, 3), "GB")


if __name__ == "__main__":
    main()
