"""Prepare the Beyond-NeRF-Underwater (neuralsea) real scenes for our trainers.

Input  (per scene): images/*.PNG (8-bit LINEAR, 300x200, very dark), config/poses_bounds.npy (LLFF, from COLMAP).
Output (per scene): images/*.png (sRGB, fixed per-scene exposure), cameras.json (OpenCV w2c + K), points3d.npz
(random points inside the camera frustums between the LLFF near/far bounds), prep_info.json.
Every method then sees exactly the same images, cameras, split and initial points.
"""
import os, json
import numpy as np
from PIL import Image


def linear_to_srgb(x):
    x = np.clip(x, 0.0, 1.0)
    return np.where(x <= 0.0031308, 12.92 * x, 1.055 * np.power(np.maximum(x, 0.0031308), 1 / 2.4) - 0.055)


def llff_to_opencv_c2w(P):
    """LLFF stores rotation columns as [down, right, back]; OpenCV camera axes are [right, down, forward]."""
    R = np.stack([P[:, 1], P[:, 0], -P[:, 2]], axis=1)
    return R, P[:, 3].copy()


def prepare_scene(src, dst, n_points=60000, target_p995=0.8, seed=0):
    if os.path.exists(os.path.join(dst, ".prepared")):
        print("  already prepared:", dst)
        return json.load(open(os.path.join(dst, "prep_info.json")))
    pb = np.load(os.path.join(src, "config", "poses_bounds.npy"))
    names = sorted(f for f in os.listdir(os.path.join(src, "images")) if f.lower().endswith(".png"))
    assert len(names) == len(pb), f"{len(names)} images but {len(pb)} poses"
    P = pb[:, :15].reshape(-1, 3, 5)
    near, far = pb[:, 15], pb[:, 16]
    H0, W0, f0 = P[0, :, 4]
    lin = [np.asarray(Image.open(os.path.join(src, "images", n)).convert("RGB")).astype(np.float32) / 255.0
           for n in names]
    h, w = lin[0].shape[:2]
    assert all(im.shape[:2] == (h, w) for im in lin), "images have different sizes"
    K = np.array([[f0 * w / W0, 0, w / 2.0], [0, f0 * h / H0, h / 2.0], [0, 0, 1]], dtype=np.float64)

    # one fixed exposure per scene (same for all methods): 99.5th percentile -> target_p995 (linear)
    p995 = float(np.percentile(np.stack(lin[::max(1, len(lin) // 20)]), 99.5))
    scale = target_p995 / max(p995, 1e-6)
    os.makedirs(os.path.join(dst, "images"), exist_ok=True)
    srgb8, frames = [], []
    for n, im, Pi in zip(names, lin, P):
        s = (linear_to_srgb(im * scale) * 255.0 + 0.5).astype(np.uint8)
        out = os.path.splitext(n)[0] + ".png"
        Image.fromarray(s).save(os.path.join(dst, "images", out))
        srgb8.append(s)
        Rc, C = llff_to_opencv_c2w(Pi)
        frames.append({"name": out, "R": Rc.T.tolist(), "t": (-Rc.T @ C).tolist()})

    # random initial points inside the frustums, depth uniform in each camera's [near, far]
    rng = np.random.default_rng(seed)
    cam = rng.integers(0, len(P), n_points)
    u, v = rng.uniform(0, w, n_points), rng.uniform(0, h, n_points)
    d = rng.uniform(near[cam], far[cam])
    dirs = np.stack([(u - K[0, 2]) / K[0, 0], (v - K[1, 2]) / K[1, 1], np.ones(n_points)], 1)
    xyz = np.empty((n_points, 3)); rgb = np.empty((n_points, 3), np.uint8)
    for i in range(len(P)):
        m = cam == i
        if not m.any():
            continue
        Rc, C = llff_to_opencv_c2w(P[i])
        xyz[m] = (dirs[m] * d[m, None]) @ Rc.T + C
        rgb[m] = srgb8[i][np.clip(v[m].astype(int), 0, h - 1), np.clip(u[m].astype(int), 0, w - 1)]
    np.savez(os.path.join(dst, "points3d.npz"), xyz=xyz.astype(np.float32), rgb=rgb)
    json.dump({"width": int(w), "height": int(h), "K": K.tolist(), "source_model": "LLFF poses_bounds (pinhole)",
               "frames": frames}, open(os.path.join(dst, "cameras.json"), "w"), indent=1)
    info = {"source": src, "n_images": len(names), "size": [int(w), int(h)], "focal_px": float(K[0, 0]),
            "exposure_scale_linear": round(scale, 4), "raw_p995_linear": round(p995, 5),
            "near_far": [float(near.min()), float(far.max())], "init": f"{n_points} random frustum points",
            "test_split": "every 8th image (index % 8 == 0)"}
    json.dump(info, open(os.path.join(dst, "prep_info.json"), "w"), indent=1)
    open(os.path.join(dst, ".prepared"), "w").close()
    return info


def check_against_colmap(dst, sparse_dir):
    """real041 only: our converted cameras vs the original COLMAP model (same world frame)."""
    from lampgs.colmap_io import load_colmap, qvec_to_rotmat
    meta = json.load(open(os.path.join(dst, "cameras.json")))
    K = np.array(meta["K"]); w, h = meta["width"], meta["height"]
    cams, ims, pts = load_colmap(sparse_dir)
    by_key = {im["name"][:8]: im for im in ims.values()}
    rot_err, ctr_err, inside = [], [], []
    for fr in meta["frames"]:
        im = by_key.get(fr["name"][:8])
        if im is None:
            continue
        R1, t1 = np.array(fr["R"]), np.array(fr["t"])
        R2, t2 = qvec_to_rotmat(im["qvec"]), im["tvec"]
        cos = np.clip((np.trace(R1.T @ R2) - 1) / 2, -1, 1)
        rot_err.append(np.degrees(np.arccos(cos)))
        ctr_err.append(np.linalg.norm(-R1.T @ t1 - (-R2.T @ t2)))
        pc = pts["xyz"] @ R1.T + t1
        front = pc[:, 2] > 0
        uv = (pc[front] @ K.T)[:, :2] / pc[front, 2:3]
        inside.append(np.mean((uv[:, 0] >= 0) & (uv[:, 0] < w) & (uv[:, 1] >= 0) & (uv[:, 1] < h)) if front.any() else 0)
    return dict(matched=len(rot_err), rot_err_deg_max=float(np.max(rot_err)), centre_err_max=float(np.max(ctr_err)),
                colmap_points_in_view_median=float(np.median(inside)))
