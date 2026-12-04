"""Depth error on LampSim (geometry only, identical for every method) + resumable one-call tab runner.

The depth of each test view is rendered from the trained Gaussians alone (colours set to zero), so 3DGS, the
water baseline, LampGS and the RIF-style field are measured in exactly the same way. Rendered z-depth is
converted to distance along the ray (Mitsuba's depth AOV) and compared in metres (LampSim poses are metric).
"""
import os, json, importlib
import numpy as np
import torch
import torch.nn.functional as F


@torch.no_grad()
def depth_metrics(params, scene, gt_dir, min_alpha=0.5):
    from gsplat import rasterization
    means = params["means"]
    zeros = torch.zeros(len(means), 3, device=means.device)
    H, W, K = scene.height, scene.width, scene.K
    ys, xs = torch.meshgrid(torch.arange(H, device=K.device, dtype=torch.float32),
                            torch.arange(W, device=K.device, dtype=torch.float32), indexing="ij")
    ray = torch.sqrt(((xs + 0.5 - K[0, 2]) / K[0, 0]) ** 2 + ((ys + 0.5 - K[1, 2]) / K[1, 1]) ** 2 + 1.0)
    rows = []
    for i in scene.test_idx:
        out, alpha, _ = rasterization(
            means=means, quats=params["quats"], scales=torch.exp(params["scales"]),
            opacities=torch.sigmoid(params["opacities"]), colors=zeros,
            viewmats=scene.viewmats[i][None], Ks=K[None], width=W, height=H, packed=False, render_mode="RGB+ED")
        z, a = out[0, ..., 3], alpha[0, ..., 0]
        pred = z * ray                                            # z-depth -> distance along the ray
        gt = np.load(os.path.join(gt_dir, os.path.splitext(scene.names[i])[0] + ".npy")).astype(np.float32).squeeze()
        gt = torch.tensor(gt, device=z.device)
        if tuple(gt.shape) != (H, W):
            gt = F.interpolate(gt[None, None], size=(H, W), mode="nearest")[0, 0]
        has_gt = torch.isfinite(gt) & (gt > 0.05)
        m = has_gt & (a > min_alpha) & torch.isfinite(pred) & (pred > 0)
        if int(m.sum()) < 100:
            continue
        p, g, zz = pred[m], gt[m], z[m]
        r = torch.maximum(p / g, g / p)
        rows.append({"name": scene.names[i],
                     "absrel": float(((p - g).abs() / g).mean()),
                     "rmse_m": float(((p - g) ** 2).mean().sqrt()),
                     "delta1": float((r < 1.25).float().mean()),
                     "coverage": float(m.sum() / has_gt.sum().clamp_min(1)),
                     "median_ratio_ray": float((p / g).median()),         # ~1.0 if the depth convention matches
                     "median_ratio_z": float((zz / g).median())})
    mean = {k: round(float(np.mean([r[k] for r in rows])), 4) for k in rows[0] if k != "name"} if rows else {}
    mean["n_test_views"] = len(rows)
    return mean, rows


def run_tab_depth(kind, run_name, cfg, project="/content/drive/MyDrive/LampGS", sync_minutes=10):
    """Same as tabrun.run_tab (copy data -> train, resumable -> upload -> verify) + depth.json for the run."""
    from google.colab import drive
    import lampgs.resume as R
    import lampgs.tabrun as T
    importlib.reload(R); importlib.reload(T)
    M = importlib.import_module(T.TRAINERS[kind]); importlib.reload(M)
    cfg = dict(cfg)
    run_dir = f"{project}/runs/{run_name}"
    gt_dir = f"{project}/data/processed/{cfg['dataset']}/{cfg['scene']}/depth"
    dep_path = f"{run_dir}/depth.json"
    if os.path.exists(f"{run_dir}/DONE.json"):
        if os.path.exists(dep_path):
            print(f"{run_name}: already finished, depth.json present: nothing to do")
            print("DEPTH:", json.load(open(dep_path))["mean"])
        else:
            print(f"{run_name}: finished earlier WITHOUT depth.json: tell Claude")
        return None

    original_evaluate = M.evaluate

    def evaluate_with_depth(*args, **kwargs):
        out = original_evaluate(*args, **kwargs)
        scene = next(x for x in list(args) + list(kwargs.values()) if hasattr(x, "test_idx"))
        mean, rows = depth_metrics(args[0], scene, gt_dir)
        os.makedirs(run_dir, exist_ok=True)
        with open(dep_path, "w") as f:
            json.dump({"mean": mean, "per_image": rows}, f, indent=1)
        print("DEPTH:", mean)
        return out

    M.evaluate = evaluate_with_depth          # depth is written just before DONE.json
    data = T.local_copy(f"{project}/data/processed/{cfg.pop('dataset')}", cfg["scene"])
    print(f"Experiment {run_name}: {T.status(project, run_name)}")
    res = M.train(cfg, data, f"{project}/runs", run_name=run_name)
    print(json.dumps(res, indent=1))
    print(f"\nUploading to Drive (waiting at most {sync_minutes} min)...")
    R.sync_drive(drive, timeout_min=sync_minutes)
    T.verify(project, run_name)
    print(("  OK       " if os.path.exists(dep_path) else "  MISSING  ") + "depth.json")
    return res
