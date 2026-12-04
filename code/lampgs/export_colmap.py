"""Export our prepared scenes to COLMAP text format for external baselines (WaterSplatting / nerfstudio etc.).

Guarantees the SAME images, resolution, cameras and test split as our own trainers (data.Scene):
- images resized exactly like Scene (LANCZOS to max_width), or copied byte-identical when no resize is needed
- files renamed '00000_<name>' so that sorted order == our frame order -> nerfstudio 'interval 8' split
  (index % 8 == 0 is test) is identical to ours; the test names are also written to split.json
- PINHOLE camera with our (scaled) K; poses = our OpenCV world-to-camera R, t; initial points = points3d.npz
"""
import os, json, shutil
import numpy as np
from PIL import Image


def rotmat_to_qvec(R):
    """Same as COLMAP's rotmat2qvec (read_write_model.py)."""
    Rxx, Ryx, Rzx, Rxy, Ryy, Rzy, Rxz, Ryz, Rzz = np.asarray(R, dtype=np.float64).flat
    K = np.array([[Rxx - Ryy - Rzz, 0, 0, 0],
                  [Ryx + Rxy, Ryy - Rxx - Rzz, 0, 0],
                  [Rzx + Rxz, Rzy + Ryz, Rzz - Rxx - Ryy, 0],
                  [Ryz - Rzy, Rzx - Rxz, Rxy - Ryx, Rxx + Ryy + Rzz]]) / 3.0
    vals, vecs = np.linalg.eigh(K)
    q = vecs[[3, 0, 1, 2], np.argmax(vals)]
    return -q if q[0] < 0 else q                        # (qw, qx, qy, qz)


def export_scene(scene_dir, out_dir, max_width, test_every=8, max_points=100_000, seed=0):
    if os.path.exists(os.path.join(out_dir, ".exported")):
        return json.load(open(os.path.join(out_dir, "split.json")))
    meta = json.load(open(os.path.join(scene_dir, "cameras.json")))
    W, H = meta["width"], meta["height"]
    s = min(1.0, max_width / W)
    w, h = int(round(W * s)), int(round(H * s))
    K = np.array(meta["K"], dtype=np.float64); K[0] *= w / W; K[1] *= h / H
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    sp = os.path.join(out_dir, "sparse", "0"); os.makedirs(sp, exist_ok=True)
    with open(os.path.join(sp, "cameras.txt"), "w") as f:
        f.write(f"1 PINHOLE {w} {h} {K[0, 0]:.10f} {K[1, 1]:.10f} {K[0, 2]:.10f} {K[1, 2]:.10f}\n")
    names, test = [], []
    with open(os.path.join(sp, "images.txt"), "w") as f:
        for i, fr in enumerate(meta["frames"]):
            src = os.path.join(scene_dir, "images", fr["name"])
            if s < 1.0:
                new = f"{i:05d}_{os.path.splitext(fr['name'])[0]}.png"
                Image.open(src).convert("RGB").resize((w, h), Image.LANCZOS).save(os.path.join(out_dir, "images", new))
            else:
                new = f"{i:05d}_{fr['name']}"
                shutil.copyfile(src, os.path.join(out_dir, "images", new))
            q = rotmat_to_qvec(fr["R"]); t = fr["t"]
            f.write(f"{i + 1} {q[0]:.12f} {q[1]:.12f} {q[2]:.12f} {q[3]:.12f} {t[0]:.12f} {t[1]:.12f} {t[2]:.12f} 1 {new}\n\n")
            names.append(new)
            if i % test_every == 0:
                test.append(new)
    pts = np.load(os.path.join(scene_dir, "points3d.npz"))
    xyz, rgb = pts["xyz"], pts["rgb"]
    if len(xyz) > max_points:
        keep = np.random.default_rng(seed).choice(len(xyz), max_points, replace=False)
        xyz, rgb = xyz[keep], rgb[keep]
    with open(os.path.join(sp, "points3D.txt"), "w") as f:
        for j, (p, c) in enumerate(zip(xyz, rgb)):
            f.write(f"{j + 1} {p[0]:.6f} {p[1]:.6f} {p[2]:.6f} {int(c[0])} {int(c[1])} {int(c[2])} 0\n")
    info = {"scene_dir": scene_dir, "size": [w, h], "n_images": len(names), "n_test": len(test),
            "n_points": int(len(xyz)), "test_every": test_every, "test_images": test}
    json.dump(info, open(os.path.join(out_dir, "split.json"), "w"), indent=1)
    open(os.path.join(out_dir, ".exported"), "w").close()
    return info


def check_export(out_dir, scene_dir):
    """Re-read the exported COLMAP text and compare with our cameras.json (pose round-trip error)."""
    meta = json.load(open(os.path.join(scene_dir, "cameras.json")))
    lines = [l for l in open(os.path.join(out_dir, "sparse", "0", "images.txt")) if l.strip()]
    err = 0.0
    for l, fr in zip(lines, meta["frames"]):
        e = l.split(); qw, qx, qy, qz = map(float, e[1:5]); t = np.array(list(map(float, e[5:8])))
        R = np.array([[1 - 2 * qy * qy - 2 * qz * qz, 2 * qx * qy - 2 * qw * qz, 2 * qx * qz + 2 * qw * qy],
                      [2 * qx * qy + 2 * qw * qz, 1 - 2 * qx * qx - 2 * qz * qz, 2 * qy * qz - 2 * qw * qx],
                      [2 * qx * qz - 2 * qw * qy, 2 * qy * qz + 2 * qw * qx, 1 - 2 * qx * qx - 2 * qy * qy]])
        err = max(err, float(np.abs(R - np.array(fr["R"])).max()), float(np.abs(t - np.array(fr["t"])).max()))
    sorted_ok = sorted(os.listdir(os.path.join(out_dir, "images"))) == [l.split()[-1] for l in lines]
    return {"images": len(lines), "pose_roundtrip_max_err": err, "sorted_order_matches_ours": sorted_ok}
