import argparse
import json
import math
import random
import struct
import time
from pathlib import Path

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from gsplat import rasterization, DefaultStrategy


MODEL_PARAM_COUNTS = {
    0: 3, 1: 4, 2: 4, 3: 5, 4: 8,
    5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12
}

MODEL_NAMES = {
    0: "SIMPLE_PINHOLE",
    1: "PINHOLE",
    2: "SIMPLE_RADIAL",
    3: "RADIAL",
    4: "OPENCV",
    5: "OPENCV_FISHEYE",
    6: "FULL_OPENCV",
    7: "FOV",
    8: "SIMPLE_RADIAL_FISHEYE",
    9: "RADIAL_FISHEYE",
    10: "THIN_PRISM_FISHEYE"
}


def read_cameras_binary(path):
    data = Path(path).read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    cameras = {}

    for _ in range(count):
        camera_id, model_id = struct.unpack_from("<ii", data, offset)
        offset += 8

        width, height = struct.unpack_from("<QQ", data, offset)
        offset += 16

        if model_id not in MODEL_PARAM_COUNTS:
            raise ValueError(f"不支持的 COLMAP 相机模型 ID: {model_id}")

        n = MODEL_PARAM_COUNTS[model_id]
        params = struct.unpack_from("<" + "d" * n, data, offset)
        offset += n * 8

        cameras[camera_id] = {
            "model_id": model_id,
            "width": width,
            "height": height,
            "params": params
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
            "camera_id": camera_id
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
        offset += 8

        xyz[i] = struct.unpack_from("<ddd", data, offset)
        offset += 24

        rgb[i] = struct.unpack_from("<BBB", data, offset)
        offset += 3 + 8

        track_len = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + track_len * 8

    return xyz, rgb / 255.0


def qvec_to_rotation(qvec):
    qw, qx, qy, qz = qvec

    return np.array([
        [
            1 - 2 * (qy*qy + qz*qz),
            2 * (qx*qy - qz*qw),
            2 * (qx*qz + qy*qw)
        ],
        [
            2 * (qx*qy + qz*qw),
            1 - 2 * (qx*qx + qz*qz),
            2 * (qy*qz - qx*qw)
        ],
        [
            2 * (qx*qz - qy*qw),
            2 * (qy*qz + qx*qw),
            1 - 2 * (qx*qx + qy*qy)
        ]
    ], dtype=np.float32)


def make_view_matrix(record):
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = qvec_to_rotation(record["qvec"])
    view[:3, 3] = np.asarray(record["tvec"], dtype=np.float32)
    return view


def compute_initial_scales(xyz_np, device, k=3):
    pts = torch.from_numpy(xyz_np).to(device)

    chunk = 1024
    scales = []

    for i in range(0, len(pts), chunk):
        distances = torch.cdist(pts[i:i + chunk], pts)
        distances[distances == 0] = float("inf")

        nearest, _ = distances.topk(
            min(k, len(pts) - 1),
            largest=False,
            dim=1
        )

        scales.append(nearest.mean(dim=1))

        del distances

    return torch.cat(scales).clamp(min=1e-4) * 1.2


def load_dataset(image_dir, model_dir, image_scale, device):
    cameras = read_cameras_binary(model_dir / "cameras.bin")
    colmap_images = read_images_binary(model_dir / "images.bin")

    xyz, rgb = read_points3d_binary(model_dir / "points3D.bin")

    if not cameras or not colmap_images:
        raise RuntimeError("COLMAP 相机或图像记录为空")

    if len(xyz) < 4:
        raise RuntimeError(f"稀疏点云数量不足: {len(xyz)}")

    image_records = []
    camera_cache = {}

    for index, name in enumerate(sorted(colmap_images), 1):
        record = colmap_images[name]
        camera_id = record["camera_id"]

        if camera_id not in cameras:
            raise RuntimeError(f"图像引用了不存在的相机 ID: {camera_id}")

        if camera_id not in camera_cache:
            camera = cameras[camera_id]
            model_id = camera["model_id"]

            if model_id != 1:
                model_name = MODEL_NAMES.get(model_id, str(model_id))
                raise RuntimeError(
                    f"当前训练模块只接受 PINHOLE 相机，"
                    f"检测到 {model_name}。"
                    f"请先使用 COLMAP image_undistorter 去畸变。"
                )

            fx, fy, cx, cy = camera["params"]

            width = int(camera["width"])
            height = int(camera["height"])

            out_w = max(1, round(width * image_scale))
            out_h = max(1, round(height * image_scale))

            k_matrix = np.array([
                [fx * image_scale, 0, cx * image_scale],
                [0, fy * image_scale, cy * image_scale],
                [0, 0, 1]
            ], dtype=np.float32)

            camera_cache[camera_id] = (
                out_w, out_h, k_matrix
            )

        out_w, out_h, k_matrix = camera_cache[camera_id]

        image_path = image_dir / name

        if not image_path.is_file():
            raise FileNotFoundError(f"缺少训练图像: {image_path}")

        with Image.open(image_path) as im:
            image_np = np.asarray(
                im.convert("RGB").resize(
                    (out_w, out_h),
                    Image.Resampling.BILINEAR
                ),
                dtype=np.float32
            ) / 255.0

        image_records.append({
            "name": name,
            "image": torch.from_numpy(image_np).to(device),
            "viewmat": torch.from_numpy(
                make_view_matrix(record)
            ).to(device),
            "K": torch.from_numpy(k_matrix.copy()).to(device)
        })

        if index % 100 == 0:
            print(f"读取图像: {index}/{len(colmap_images)}", flush=True)

    dimensions = {
        (r["image"].shape[1], r["image"].shape[0])
        for r in image_records
    }

    if len(dimensions) != 1:
        raise RuntimeError("当前训练模块要求所有输入图像具有相同尺寸")

    width, height = next(iter(dimensions))

    return image_records, xyz, rgb, width, height


def ssim_loss(pred, target):
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)

    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)

    sigma_x = F.avg_pool2d(x*x, 11, stride=1, padding=5) - mu_x*mu_x
    sigma_y = F.avg_pool2d(y*y, 11, stride=1, padding=5) - mu_y*mu_y
    sigma_xy = F.avg_pool2d(x*y, 11, stride=1, padding=5) - mu_x*mu_y

    c1 = 0.01**2
    c2 = 0.03**2

    ssim = (
        (2*mu_x*mu_y + c1) * (2*sigma_xy + c2)
    ) / (
        (mu_x*mu_x + mu_y*mu_y + c1) *
        (sigma_x + sigma_y + c2) + 1e-8
    )

    return 1.0 - ssim.mean()


def save_preview(render, target, output_dir, step):
    render_np = (
        render.detach().clamp(0, 1).cpu().numpy() * 255
    ).astype(np.uint8)

    target_np = (
        target.detach().clamp(0, 1).cpu().numpy() * 255
    ).astype(np.uint8)

    Image.fromarray(render_np).save(
        output_dir / f"render_step_{step:05d}.png"
    )

    Image.fromarray(target_np).save(
        output_dir / f"target_step_{step:05d}.png"
    )


def main():
    parser = argparse.ArgumentParser(
        description="通用 gsplat 3DGS 训练模块"
    )

    parser.add_argument("--image-dir", required=True)
    parser.add_argument("--model-dir", required=True)
    parser.add_argument("--output-dir", required=True)

    parser.add_argument("--iterations", type=int, default=15000)
    parser.add_argument("--image-scale", type=float, default=0.5)
    parser.add_argument("--sh-degree", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--preview-interval", type=int, default=500)

    args = parser.parse_args()

    image_dir = Path(args.image_dir).resolve()
    model_dir = Path(args.model_dir).resolve()
    output_dir = Path(args.output_dir).resolve()

    for required in (
        "cameras.bin",
        "images.bin",
        "points3D.bin"
    ):
        if not (model_dir / required).is_file():
            raise FileNotFoundError(
                f"COLMAP 模型缺少文件: {required}"
            )

    if not image_dir.is_dir():
        raise FileNotFoundError(
            f"图像目录不存在: {image_dir}"
        )

    if args.iterations < 1:
        raise ValueError("训练迭代次数必须大于 0")

    if not 0 < args.image_scale <= 1:
        raise ValueError("图像缩放比例必须在 (0,1] 范围内")

    if not 0 <= args.sh_degree <= 3:
        raise ValueError("当前训练脚本支持 SH degree 0 到 3")

    if args.preview_interval < 0:
        raise ValueError("preview-interval 不能小于 0")

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA 不可用，无法启动 gsplat CUDA 训练")

    checkpoint_path = (
        output_dir / f"checkpoint_{args.iterations}.pt"
    )

    if checkpoint_path.exists():
        raise FileExistsError(
            f"训练结果已经存在，不覆盖：{checkpoint_path}"
        )

    if output_dir.exists() and any(output_dir.iterdir()):
        raise FileExistsError(
            f"输出目录不是空目录，为避免覆盖已有文件而停止：{output_dir}"
        )

    output_dir.mkdir(parents=True, exist_ok=True)

    config = vars(args).copy()
    config.update({
        "image_dir": str(image_dir),
        "model_dir": str(model_dir),
        "output_dir": str(output_dir),
        "device": "cuda",
        "gsplat_version": "1.5.3"
    })

    (output_dir / "training_config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2),
        encoding="utf-8"
    )

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    torch.cuda.manual_seed_all(args.seed)

    torch.cuda.reset_peak_memory_stats()

    print("GPU:", torch.cuda.get_device_name(0))
    print("读取 COLMAP 数据集...", flush=True)

    records, xyz_np, rgb_np, width, height = load_dataset(
        image_dir,
        model_dir,
        args.image_scale,
        "cuda"
    )

    print(
        f"图像数量: {len(records)} | "
        f"初始点数量: {len(xyz_np)} | "
        f"分辨率: {width}x{height}",
        flush=True
    )

    device = "cuda"
    n = len(xyz_np)

    print("计算初始 Gaussian 尺度...", flush=True)

    init_scales = compute_initial_scales(xyz_np, device)

    log_scales = (
        torch.log(init_scales)
        .unsqueeze(1)
        .repeat(1, 3)
    )

    c0 = 0.28209479177387814

    sh_coeffs = torch.zeros(
        (n, (args.sh_degree + 1)**2, 3),
        device=device
    )

    sh_coeffs[:, 0, :] = (
        torch.from_numpy(rgb_np).to(device) - 0.5
    ) / c0

    quats = torch.zeros((n, 4), device=device)
    quats[:, 0] = 1.0
    quats[:, 1:] = (
        torch.rand((n, 3), device=device) - 0.5
    ) * 0.1

    quats = F.normalize(quats, dim=-1)

    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(
            torch.from_numpy(xyz_np).to(device)
        ),
        "scales": torch.nn.Parameter(log_scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(
            torch.full(
                (n,),
                math.log(0.1 / 0.9),
                device=device
            )
        ),
        "sh0": torch.nn.Parameter(sh_coeffs[:, :1, :]),
        "shN": torch.nn.Parameter(sh_coeffs[:, 1:, :])
    })

    lrs = {
        "means": 1.6e-4,
        "scales": 5.0e-3,
        "quats": 1.0e-3,
        "opacities": 5.0e-2,
        "sh0": 2.5e-3,
        "shN": 2.5e-3 / 20
    }

    optimizers = {
        name: torch.optim.Adam(
            [params[name]],
            lr=lrs[name]
        )
        for name in params.keys()
    }

    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        refine_start_iter=500,
        refine_stop_iter=2500,
        refine_every=100,
        absgrad=True
    )

    strategy.check_sanity(params, optimizers)

    state = strategy.initialize_state(scene_scale=1.0)

    print(
        f"初始 Gaussian 数量: {len(params['means'])}",
        flush=True
    )

    print(
        f"开始训练，共 {args.iterations} 次迭代",
        flush=True
    )

    start = time.time()
    loss_history = []

    for step in range(1, args.iterations + 1):
        sample = random.choice(records)

        target = sample["image"].unsqueeze(0)
        viewmat = sample["viewmat"].unsqueeze(0)
        k = sample["K"].unsqueeze(0)

        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)

        sh = torch.cat(
            [params["sh0"], params["shN"]],
            dim=1
        )

        rendered, alpha, info = rasterization(
            means=params["means"],
            quats=F.normalize(params["quats"], dim=-1),
            scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]),
            colors=sh,
            viewmats=viewmat,
            Ks=k,
            width=width,
            height=height,
            near_plane=0.01,
            far_plane=100.0,
            packed=True,
            sh_degree=args.sh_degree,
            rasterize_mode="antialiased",
            absgrad=True
        )

        loss_l1 = F.l1_loss(rendered, target)
        loss_ssim = ssim_loss(rendered, target)
        loss = 0.8 * loss_l1 + 0.2 * loss_ssim

        strategy.step_pre_backward(
            params,
            optimizers,
            state,
            step,
            info
        )

        loss.backward()

        strategy.step_post_backward(
            params,
            optimizers,
            state,
            step,
            info,
            packed=True
        )

        for opt in optimizers.values():
            opt.step()

        loss_history.append(float(loss.detach().cpu()))

        if (
            step == 1
            or step % 100 == 0
            or step == args.iterations
        ):
            torch.cuda.synchronize()

            elapsed = time.time() - start

            print(
                f"迭代 {step:5d}/{args.iterations} | "
                f"Loss={loss.item():.5f} | "
                f"L1={loss_l1.item():.5f} | "
                f"Gaussian={len(params['means'])} | "
                f"{elapsed:.0f}s",
                flush=True
            )

        if (
            args.preview_interval > 0
            and (
                step % args.preview_interval == 0
                or step == args.iterations
            )
        ):
            save_preview(
                rendered[0],
                target[0],
                output_dir,
                step
            )

    checkpoint = {
        "means": params["means"].detach().cpu(),
        "quats": F.normalize(
            params["quats"].detach(),
            dim=-1
        ).cpu(),
        "scales": torch.exp(
            params["scales"].detach()
        ).cpu(),
        "opacities": torch.sigmoid(
            params["opacities"].detach()
        ).cpu(),
        "sh0": params["sh0"].detach().cpu(),
        "shN": params["shN"].detach().cpu(),
        "sh_degree": args.sh_degree,
        "loss_history": loss_history,
        "image_scale": args.image_scale,
        "iterations": args.iterations
    }

    torch.save(checkpoint, checkpoint_path)

    elapsed = time.time() - start

    print("\n========== 训练完成 ==========")
    print(f"最终 Gaussian 数量: {len(params['means']):,}")
    print(
        "显存峰值: "
        f"{torch.cuda.max_memory_allocated() / 1024**3:.3f} GB"
    )
    print(f"训练耗时: {elapsed:.1f}s")
    print(f"Checkpoint: {checkpoint_path}")


if __name__ == "__main__":
    main()
