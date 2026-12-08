from pathlib import Path
import math
import random
import struct
import time

import numpy as np
from PIL import Image

import torch
import torch.nn.functional as F
from gsplat import rasterization, DefaultStrategy


# -------------------- 路径与训练配置 --------------------
PROJECT_DIR = Path(r"D:\ORB_SLAM3_Data\3DGS_Project")
DATASET_DIR = Path(
    r"D:\ORB_SLAM3_Data\multimodal_project\gaussian_results\test_02_dataset_pose_fixed"
)
MODEL_DIR = Path(
    r"D:\ORB_SLAM3_Data\multimodal_project\gaussian_results\colmap_work\triangulated"
)
OUTPUT_DIR = PROJECT_DIR / "output_opt"

IMAGE_SCALE = 0.5          # 960x540 -> 480x270
ITERATIONS = 3000          # 正式训练轮数
RANDOM_SEED = 42
NEAR_PLANE = 0.01
FAR_PLANE = 100.0
SH_DEGREE = 3              # 球谐阶数 3

DEVICE = "cuda"


def read_cameras_binary(path):
    data = Path(path).read_bytes()
    offset = 0
    count = struct.unpack_from("<Q", data, offset)[0]
    offset += 8
    cameras = {}
    model_param_counts = {0: 3, 1: 4, 2: 4, 3: 5, 4: 8, 5: 8, 6: 12, 7: 5, 8: 4, 9: 5, 10: 12}
    for _ in range(count):
        camera_id, model_id = struct.unpack_from("<ii", data, offset)
        offset += 8
        width, height = struct.unpack_from("<QQ", data, offset)
        offset += 16
        n_params = model_param_counts[model_id]
        params = struct.unpack_from("<" + "d" * n_params, data, offset)
        offset += n_params * 8
        cameras[camera_id] = {"model_id": model_id, "width": width, "height": height, "params": params}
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
        images[name] = {"image_id": image_id, "qvec": qvec, "tvec": tvec, "camera_id": camera_id}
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
        offset += 3
        offset += 8
        track_len = struct.unpack_from("<Q", data, offset)[0]
        offset += 8 + track_len * 8
    return xyz, rgb / 255.0


def qvec_to_rotation(qvec):
    qw, qx, qy, qz = qvec
    return np.array([
        [1 - 2*(qy*qy + qz*qz), 2*(qx*qy - qz*qw), 2*(qx*qz + qy*qw)],
        [2*(qx*qy + qz*qw), 1 - 2*(qx*qx + qz*qz), 2*(qy*qz - qx*qw)],
        [2*(qx*qz - qy*qw), 2*(qy*qz + qx*qw), 1 - 2*(qx*qx + qy*qy)],
    ], dtype=np.float32)


def make_view_matrix(image_record):
    rotation = qvec_to_rotation(image_record["qvec"])
    translation = np.asarray(image_record["tvec"], dtype=np.float32)
    view = np.eye(4, dtype=np.float32)
    view[:3, :3] = rotation
    view[:3, 3] = translation
    return view


def compute_initial_scales(xyz_np, k=3):
    pts = torch.from_numpy(xyz_np).to(DEVICE)
    chunk = 5000
    scales = []
    for i in range(0, len(pts), chunk):
        d = torch.cdist(pts[i:i+chunk], pts)
        d[d == 0] = float('inf')
        knn_d, _ = d.topk(k, largest=False, dim=1)
        scales.append(knn_d.mean(dim=1))
    mean_dist = torch.cat(scales)
    return mean_dist.clamp(min=1e-4) * 1.2


def load_dataset():
    cameras = read_cameras_binary(MODEL_DIR / "cameras.bin")
    colmap_images = read_images_binary(MODEL_DIR / "images.bin")
    xyz, rgb = read_points3d_binary(MODEL_DIR / "points3D.bin")
    
    camera = next(iter(cameras.values()))
    fx, fy, cx, cy = camera["params"]
    width, height = int(camera["width"]), int(camera["height"])
    out_w = int(round(width * IMAGE_SCALE))
    out_h = int(round(height * IMAGE_SCALE))
    
    k = np.array([
        [fx * IMAGE_SCALE, 0, cx * IMAGE_SCALE],
        [0, fy * IMAGE_SCALE, cy * IMAGE_SCALE],
        [0, 0, 1],
    ], dtype=np.float32)
    
    image_records = []
    image_dir = DATASET_DIR / "images"
    for name in sorted(colmap_images):
        record = colmap_images[name]
        with Image.open(image_dir / name) as im:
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
    x = pred.permute(0, 3, 1, 2)
    y = target.permute(0, 3, 1, 2)
    mu_x = F.avg_pool2d(x, 11, stride=1, padding=5)
    mu_y = F.avg_pool2d(y, 11, stride=1, padding=5)
    sigma_x = F.avg_pool2d(x*x, 11, stride=1, padding=5) - mu_x*mu_x
    sigma_y = F.avg_pool2d(y*y, 11, stride=1, padding=5) - mu_y*mu_y
    sigma_xy = F.avg_pool2d(x*y, 11, stride=1, padding=5) - mu_x*mu_y
    c1, c2 = 0.01**2, 0.03**2
    ssim = ((2*mu_x*mu_y + c1) * (2*sigma_xy + c2)) / (
        (mu_x*mu_x + mu_y*mu_y + c1) * (sigma_x + sigma_y + c2) + 1e-8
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
    
    OUTPUT_DIR.mkdir(parents=True, exist_ok=True)
    print("GPU：", torch.cuda.get_device_name(0))
    
    records, xyz_np, rgb_np, width, height = load_dataset()
    print(f"图像：{len(records)} | 初始点：{len(xyz_np)} | 分辨率：{width}x{height}")
    
    N = len(xyz_np)
    
    # 1. 基于最近邻距离初始化尺度
    init_scales = compute_initial_scales(xyz_np)
    log_scales = torch.log(init_scales).unsqueeze(1).repeat(1, 3)
    
    # 2. SH DC 分量正确初始化
    C0 = 0.28209479177387814
    sh_coeffs = torch.zeros((N, (SH_DEGREE + 1) ** 2, 3), device=DEVICE)
    sh_coeffs[:, 0, :] = (torch.from_numpy(rgb_np).to(DEVICE) - 0.5) / C0
    
    # 3. 单位四元数 + 小随机扰动
    quats = torch.zeros((N, 4), device=DEVICE)
    quats[:, 0] = 1.0
    quats[:, 1:] = (torch.rand((N, 3), device=DEVICE) - 0.5) * 0.1
    quats = F.normalize(quats, dim=-1)
    
    # 4. 使用 ParameterDict 分类管理参数
    params = torch.nn.ParameterDict({
        "means": torch.nn.Parameter(torch.from_numpy(xyz_np).to(DEVICE)),
        "scales": torch.nn.Parameter(log_scales),
        "quats": torch.nn.Parameter(quats),
        "opacities": torch.nn.Parameter(torch.full((N,), math.log(0.1 / 0.9), device=DEVICE)),
        "sh0": torch.nn.Parameter(sh_coeffs[:, :1, :]),      # DC
        "shN": torch.nn.Parameter(sh_coeffs[:, 1:, :]),      # 高阶
    })
    
    lrs = {"means": 1.6e-4, "scales": 5.0e-3, "quats": 1.0e-3, "opacities": 5.0e-2, "sh0": 2.5e-3, "shN": 2.5e-3 / 20}
    optimizers = {name: torch.optim.Adam([params[name]], lr=lrs[name]) for name in params.keys()}
    
    # 5. 密度控制策略（去掉极端大尺度）
    strategy = DefaultStrategy(
        prune_opa=0.005,
        grow_grad2d=0.0002,
        refine_start_iter=500,
        refine_stop_iter=2500,
        refine_every=100,
        absgrad=True,
    )
    strategy.check_sanity(params, optimizers)
    state = strategy.initialize_state(scene_scale=1.0)
    
    print(f"初始高斯数：{len(params['means'])} | 开始训练……")
    start = time.time()
    loss_history = []
    
    for step in range(1, ITERATIONS + 1):
        sample = random.choice(records)
        target = sample["image"].unsqueeze(0)
        viewmat = sample["viewmat"].unsqueeze(0)
        k = sample["K"].unsqueeze(0)
        
        for opt in optimizers.values():
            opt.zero_grad(set_to_none=True)
        
        sh = torch.cat([params["sh0"], params["shN"]], dim=1)
        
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
            near_plane=NEAR_PLANE,
            far_plane=FAR_PLANE,
            packed=True,
            sh_degree=SH_DEGREE,
            rasterize_mode="antialiased",
            absgrad=True,
        )
        
        loss_l1 = F.l1_loss(rendered, target)
        loss_ssim = ssim_loss(rendered, target)
        loss = 0.8 * loss_l1 + 0.2 * loss_ssim
        
        # 6. 正确调用策略顺序
        strategy.step_pre_backward(params, optimizers, state, step, info)
        loss.backward()
        strategy.step_post_backward(params, optimizers, state, step, info, packed=True)
        
        for opt in optimizers.values():
            opt.step()
        
        loss_history.append(float(loss.detach().cpu()))
        
        if step == 1 or step % 100 == 0 or step == ITERATIONS:
            torch.cuda.synchronize()
            n_gauss = len(params["means"])
            elapsed = time.time() - start
            print(f"迭代 {step:5d}/{ITERATIONS} | Loss={loss.item():.5f} | L1={loss_l1.item():.5f} | 高斯数={n_gauss} | {elapsed:.0f}s")
            
        if step % 500 == 0 or step == ITERATIONS:
            save_preview(rendered[0], target[0], step)
    
    checkpoint = {
        "means": params["means"].detach().cpu(),
        "quats": F.normalize(params["quats"].detach(), dim=-1).cpu(),
        "scales": torch.exp(params["scales"].detach()).cpu(),
        "opacities": torch.sigmoid(params["opacities"].detach()).cpu(),
        "sh0": params["sh0"].detach().cpu(),
        "shN": params["shN"].detach().cpu(),
        "sh_degree": SH_DEGREE,
        "loss_history": loss_history,
        "image_scale": IMAGE_SCALE,
        "iterations": ITERATIONS,
    }
    torch.save(checkpoint, OUTPUT_DIR / f"checkpoint_{ITERATIONS}.pt")
    print(f"\n最终高斯数：{len(params['means'])}")
    print(f"显存峰值：{torch.cuda.max_memory_allocated() / 1024**3:.3f} GB")

if __name__ == "__main__":
    main()
