"""Baseline 3D Gaussian Splatting trainer (gsplat) with crash-safe resume.
Optional: cfg['eval_every'] > 0 records test/train PSNR during training (eval_curve.csv)."""
import os, time, json, csv
import numpy as np
import torch
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from lampgs.resume import Run, seed_everything
from lampgs.data import Scene
from lampgs.losses import ssim, psnr

C0 = 0.28209479177387814

DEFAULT_CONFIG = dict(
    method="3dgs", scene="IUI3-RedSea", max_width=1400, test_every=8, seed=0,
    iters=30000, sh_degree=3, sh_degree_interval=1000, ssim_lambda=0.2,
    init_opacity=0.1, init_scale=1.0,
    lr_means=1.6e-4, lr_scales=5e-3, lr_quats=1e-3, lr_opacities=5e-2, lr_sh0=2.5e-3, lr_shN=2.5e-3 / 20,
    refine_start=500, refine_stop=15000, refine_every=100, reset_every=3000,
    save_every_iters=2000, save_every_minutes=10,
)


def knn_mean_dist(x, k=3, chunk=4096):
    out = []
    for i in range(0, len(x), chunk):
        d, _ = torch.cdist(x[i:i + chunk], x).topk(k + 1, largest=False)
        out.append(d[:, 1:].mean(1))
    return torch.cat(out)


def init_params(scene, cfg):
    pts, rgb = scene.points, scene.points_rgb
    n = len(pts)
    dist = knn_mean_dist(pts).clamp_min(1e-7)
    return {"means": pts.clone(),
            "scales": torch.log(dist * cfg["init_scale"])[:, None].repeat(1, 3),
            "quats": torch.rand(n, 4, device=pts.device),
            "opacities": torch.logit(torch.full((n,), cfg["init_opacity"], device=pts.device)),
            "sh0": ((rgb - 0.5) / C0)[:, None, :],
            "shN": torch.zeros(n, (cfg["sh_degree"] + 1) ** 2 - 1, 3, device=pts.device)}


def make_params_and_optimizers(tensors, scene, cfg):
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in tensors.items()})
    lrs = {"means": cfg["lr_means"] * scene.scene_scale, "scales": cfg["lr_scales"], "quats": cfg["lr_quats"],
           "opacities": cfg["lr_opacities"], "sh0": cfg["lr_sh0"], "shN": cfg["lr_shN"]}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / cfg["iters"]))
    return params, opts, sched


def render(params, viewmat, K, W, H, sh_degree):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    img, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H, sh_degree=sh_degree, packed=False)
    return img[0].clamp(0, 1), alpha[0], info


@torch.no_grad()
def quick_psnr(params, scene, ids, sh_degree):
    vals = []
    for i in ids:
        pred, _, _ = render(params, scene.viewmats[i], scene.K, scene.width, scene.height, sh_degree)
        vals.append(psnr(pred, scene.image(i)).item())
    return float(np.mean(vals))


@torch.no_grad()
def evaluate(params, scene, cfg, out_dir=None, lpips_fn=None):
    rows = []
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    for i in scene.test_idx:
        pred, _, _ = render(params, scene.viewmats[i], scene.K, scene.width, scene.height, cfg["sh_degree"])
        gt = scene.image(i)
        p, g = pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        row = {"name": scene.names[i], "psnr": psnr(p, g).item(), "ssim": ssim(p, g).item()}
        if lpips_fn is not None:
            row["lpips"] = lpips_fn(p * 2 - 1, g * 2 - 1).item()
        rows.append(row)
        if out_dir and len(rows) <= cfg.get("n_save_renders", 5):
            both = torch.cat([gt, pred], 1).mul(255).byte().cpu().numpy()
            Image.fromarray(both).save(os.path.join(out_dir, f"{os.path.splitext(scene.names[i])[0]}_gt_pred.jpg"), quality=88)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}
    return mean, rows


def train(cfg, data_dir, runs_dir, run_name=None):
    cfg = {**DEFAULT_CONFIG, **cfg}
    run_name = run_name or f"{cfg['method']}_{cfg['scene']}_s{cfg['seed']}_{cfg['iters'] // 1000}k"
    run = Run(runs_dir, run_name, cfg, every_iters=cfg["save_every_iters"],
              every_minutes=cfg["save_every_minutes"], keep_last=cfg.get("keep_last", 2))
    if run.is_done():
        print("Already finished:", run.done_info()["results"])
        return run.done_info()["results"]

    seed_everything(cfg["seed"])
    scene = Scene(os.path.join(data_dir, cfg["scene"]), cfg["max_width"], cfg["test_every"])
    print(f"Scene {cfg['scene']}: {len(scene.train_idx)} train / {len(scene.test_idx)} test views, "
          f"{scene.width}x{scene.height}, {len(scene.points)} init points, scene scale {scene.scene_scale:.3f}")

    strategy = DefaultStrategy(refine_start_iter=cfg["refine_start"], refine_stop_iter=cfg["refine_stop"],
                               refine_every=cfg["refine_every"], reset_every=cfg["reset_every"], grow_grad2d=cfg.get("grow_grad2d", 0.0002), verbose=False)
    state = run.load(map_location="cuda")
    if state is None:
        params, opts, sched = make_params_and_optimizers(init_params(scene, cfg), scene, cfg)
        strat_state = strategy.initialize_state(scene_scale=scene.scene_scale)
        start = 0
    else:
        params, opts, sched = make_params_and_optimizers(
            {k: v.cuda() for k, v in state["params"].items()}, scene, cfg)
        for k in opts:
            opts[k].load_state_dict(state["optimizers"][k])
        sched.load_state_dict(state["scheduler"])
        strat_state = state["strategy"]
        start = state["iteration"] + 1
    strategy.check_sanity(params, opts)

    def snapshot():
        return {"params": {k: v.detach() for k, v in params.items()},
                "optimizers": {k: o.state_dict() for k, o in opts.items()},
                "scheduler": sched.state_dict(), "strategy": strat_state}

    eval_every = cfg.get("eval_every", 0)
    curve_path = os.path.join(run.dir, "eval_curve.csv")
    train_probe = scene.train_idx[:: max(1, len(scene.train_idx) // 4)][:4]

    t0, train_ids = time.time(), scene.train_idx
    order = np.random.permutation(train_ids)
    for it in range(start, cfg["iters"]):
        i = int(order[it % len(order)])
        if it % len(order) == len(order) - 1:
            order = np.random.permutation(train_ids)
        sh_deg = min(it // cfg["sh_degree_interval"], cfg["sh_degree"])
        pred, alpha, info = render(params, scene.viewmats[i], scene.K, scene.width, scene.height, sh_deg)
        gt = scene.image(i)
        l1 = (pred - gt).abs().mean()
        s = ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - cfg["ssim_lambda"]) * l1 + cfg["ssim_lambda"] * (1 - s)

        strategy.step_pre_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info,
                                    packed=False)
        if cfg.get("max_gaussians") and len(params["means"]) > cfg["max_gaussians"] and strategy.refine_stop_iter > it:
            strategy.refine_stop_iter = it
            print(f"   densification stopped at iter {it}: {len(params['means'])} Gaussians")

        run.log(it, {"loss": loss.item(), "l1": l1.item(), "num_gs": len(params["means"])}, every=100)
        if eval_every and (it + 1) % eval_every == 0:
            te = quick_psnr(params, scene, scene.test_idx, sh_deg)
            tr = quick_psnr(params, scene, train_probe, sh_deg)
            new = not os.path.exists(curve_path)
            with open(curve_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["iteration", "test_psnr", "train_psnr", "num_gs"])
                w.writerow([it + 1, round(te, 3), round(tr, 3), len(params["means"])])
            print(f"   eval @ {it + 1}: test PSNR {te:.2f} | train PSNR {tr:.2f}")
        if it % 1000 == 0:
            el = time.time() - t0
            print(f"iter {it:6d}  loss {loss.item():.4f}  gaussians {len(params['means']):8d}  "
                  f"{(it - start + 1) / max(el, 1e-6):.1f} it/s")
        run.maybe_save(it, snapshot)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda()
    mean, rows = evaluate(params, scene, cfg, os.path.join(run.dir, "test_renders"), lpips_fn)
    with open(os.path.join(run.dir, "test_per_image.json"), "w") as f:
        json.dump(rows, f, indent=1)
    if cfg.get("save_model", False):
        torch.save({k: v.detach().cpu() for k, v in params.items()}, os.path.join(run.dir, "gaussians_final.pt"))
    results = {**{k: round(v, 4) for k, v in mean.items()}, "num_gaussians": len(params["means"]),
               "minutes_this_session": round((time.time() - t0) / 60, 1)}
    run.finish(results, keep_final_checkpoint=False)
    return results
