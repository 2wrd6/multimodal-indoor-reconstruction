import struct
from pathlib import Path
import numpy as np
import torch

CKPT = Path(r"D:\ORB_SLAM3_Data\3DGS_Project\output_opt\checkpoint_3000.pt")
OUT = Path(r"D:\ORB_SLAM3_Data\3DGS_Project\output_opt\scene_opt.ply")
MAX_SCALE = 10.0

def write_ply(path, means, quats, scales, opacities, sh0, shN):
    N = means.shape[0]
    shN_flat = shN.transpose(0, 2, 1).reshape(N, -1)
    n_rest = shN_flat.shape[1]
    header = ["ply", "format binary_little_endian 1.0", f"element vertex {N}"]
    props = ["x", "y", "z", "nx", "ny", "nz", "f_dc_0", "f_dc_1", "f_dc_2"]
    props += [f"f_rest_{i}" for i in range(n_rest)]
    props += ["opacity", "scale_0", "scale_1", "scale_2", "rot_0", "rot_1", "rot_2", "rot_3"]
    header += [f"property float {p}" for p in props]
    header.append("end_header")
    with open(path, "wb") as f:
        f.write(("\n".join(header) + "\n").encode("ascii"))
        for i in range(N):
            vals = [means[i, 0], means[i, 1], means[i, 2], 0.0, 0.0, 0.0,
                    sh0[i, 0, 0], sh0[i, 0, 1], sh0[i, 0, 2]]
            vals += shN_flat[i].tolist()
            vals += [opacities[i], scales[i, 0], scales[i, 1], scales[i, 2],
                     quats[i, 0], quats[i, 1], quats[i, 2], quats[i, 3]]
            f.write(struct.pack("<" + "f" * len(vals), *vals))

def main():
    ckpt = torch.load(CKPT, map_location="cpu")
    means = ckpt["means"].numpy()
    quats = ckpt["quats"].numpy()
    scales = ckpt["scales"].numpy()
    opacities = ckpt["opacities"].numpy()
    sh0 = ckpt["sh0"].numpy()
    shN = ckpt["shN"].numpy()

    print(f"原始高斯数：{len(means)}")
    print(f"opacity mean/min/max: {opacities.mean():.4f} / {opacities.min():.6f} / {opacities.max():.6f}")
    print(f"scale mean/min/max: {scales.mean():.4f} / {scales.min():.6f} / {scales.max():.4f}")

    keep = scales.max(axis=1) <= MAX_SCALE
    print(f"过滤 scale>{MAX_SCALE} 的高斯：{int((~keep).sum())} 个")
    means = means[keep]; quats = quats[keep]; scales = scales[keep]
    opacities = opacities[keep]; sh0 = sh0[keep]; shN = shN[keep]

    eps = 1e-6
    opacities_logit = np.log(np.clip(opacities, eps, 1-eps) / (1 - np.clip(opacities, eps, 1-eps)))
    scales_log = np.log(np.clip(scales, eps, None))
    quats = quats / np.clip(np.linalg.norm(quats, axis=1, keepdims=True), eps, None)

    write_ply(OUT, means, quats, scales_log, opacities_logit, sh0, shN)
    print(f"导出完成：{OUT}")
    print(f"导出高斯数：{len(means)}")

if __name__ == "__main__":
    main()
