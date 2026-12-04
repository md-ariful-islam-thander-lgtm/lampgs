"""Water baseline: 3DGS + sunlight underwater image formation (SeaSplat-style, global constants).

    I = J * exp(-beta_D * z) + B_inf * (1 - exp(-beta_B * z))
"""
import os, time, json, csv
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from lampgs.resume import Run, seed_everything
from lampgs.data import Scene
from lampgs.losses import ssim, psnr
from lampgs.train_3dgs import DEFAULT_CONFIG as BASE_CONFIG, init_params, make_params_and_optimizers

WATER_CONFIG = dict(BASE_CONFIG, method="water", medium_start=3000, lr_medium=1e-2, z_far_factor=10.0)


def inv_softplus(x):
    return x + torch.log(-torch.expm1(-x))


class Medium(torch.nn.Module):
    """Global per-channel water parameters (constant for the whole scene)."""
    def __init__(self, beta_init, binf_init):
        super().__init__()
        b = torch.full((3,), float(beta_init))
        self.raw_beta_d = torch.nn.Parameter(inv_softplus(b))
        self.raw_beta_b = torch.nn.Parameter(inv_softplus(b))
        self.raw_binf = torch.nn.Parameter(torch.logit(torch.as_tensor(binf_init, dtype=torch.float32).clamp(0.02, 0.98)))

    def values(self):
        return F.softplus(self.raw_beta_d), F.softplus(self.raw_beta_b), torch.sigmoid(self.raw_binf)

    def forward(self, J, z):
        bd, bb, binf = self.values()
        direct = J * torch.exp(-bd * z)
        back = binf * (1 - torch.exp(-bb * z))
        return direct + back, direct, back


def render_rgbd(params, viewmat, K, W, H, sh_degree):
    colors = torch.cat([params["sh0"], params["shN"]], 1)
    out, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H, sh_degree=sh_degree,
        packed=False, render_mode="RGB+ED")
    return out[0, ..., :3], out[0, ..., 3:4], alpha[0], info


def compose(J, depth, alpha, medium, z_far, use_medium):
    if not use_medium:
        return J.clamp(0, 1), J, torch.zeros_like(J)
    z = alpha * depth + (1 - alpha) * z_far
    I, direct, back = medium(J, z)
    return I.clamp(0, 1), direct, back


def median_point_depth(scene):
    v = scene.viewmats[scene.train_idx]
    p = torch.cat([scene.points, torch.ones_like(scene.points[:, :1])], 1)
    z = torch.einsum("vij,nj->vni", v, p)[..., 2]
    return float(z[z > 0].median())


@torch.no_grad()
def evaluate(params, medium, scene, cfg, z_far, out_dir=None, lpips_fn=None):
    rows = []
    if out_dir:
        os.makedirs(out_dir, exist_ok=True)
    for i in scene.test_idx:
        J, d, a, _ = render_rgbd(params, scene.viewmats[i], scene.K, scene.width, scene.height, cfg["sh_degree"])
        I, _, _ = compose(J, d, a, medium, z_far, True)
        gt = scene.image(i)
        p, g = I.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        row = {"name": scene.names[i], "psnr": psnr(p, g).item(), "ssim": ssim(p, g).item()}
        if lpips_fn is not None:
            row["lpips"] = lpips_fn(p * 2 - 1, g * 2 - 1).item()
        rows.append(row)
        if out_dir and len(rows) <= cfg.get("n_save_renders", 5):
            dv = (d / (d.max() + 1e-6)).repeat(1, 1, 3)
            panel = torch.cat([gt, I, J.clamp(0, 1), dv], 1).mul(255).byte().cpu().numpy()
            Image.fromarray(panel).save(os.path.join(
                out_dir, f"{os.path.splitext(scene.names[i])[0]}_gt_render_restored_depth.jpg"), quality=88)
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}
    return mean, rows


@torch.no_grad()
def quick_psnr(params, medium, scene, ids, sh_degree, z_far, use_medium):
    vals = []
    for i in ids:
        J, d, a, _ = render_rgbd(params, scene.viewmats[i], scene.K, scene.width, scene.height, sh_degree)
        I, _, _ = compose(J, d, a, medium, z_far, use_medium)
        vals.append(psnr(I, scene.image(i)).item())
    return float(np.mean(vals))


def train(cfg, data_dir, runs_dir, run_name=None):
    cfg = {**WATER_CONFIG, **cfg}
    run_name = run_name or f"{cfg['method']}_{cfg['scene']}_s{cfg['seed']}_{cfg['iters'] // 1000}k"
    run = Run(runs_dir, run_name, cfg, every_iters=cfg["save_every_iters"], every_minutes=cfg["save_every_minutes"], keep_last=cfg.get("keep_last", 2))
    if run.is_done():
        print("Already finished:", run.done_info()["results"])
        return run.done_info()["results"]

    seed_everything(cfg["seed"])
    scene = Scene(os.path.join(data_dir, cfg["scene"]), cfg["max_width"], cfg["test_every"])
    med_depth = median_point_depth(scene)
    z_far = cfg["z_far_factor"] * med_depth
    mean_color = scene.images[scene.train_idx].float().mean((0, 1, 2)) / 255.0
    print(f"Scene {cfg['scene']}: {len(scene.train_idx)} train / {len(scene.test_idx)} test, "
          f"{scene.width}x{scene.height}, median depth {med_depth:.3f}, z_far {z_far:.2f}")

    strategy = DefaultStrategy(refine_start_iter=cfg["refine_start"], refine_stop_iter=cfg["refine_stop"],
                               refine_every=cfg["refine_every"], reset_every=cfg["reset_every"], grow_grad2d=cfg.get("grow_grad2d", 0.0002), verbose=False)
    medium = Medium(beta_init=0.5 / med_depth, binf_init=mean_color.cpu()).cuda()
    opt_med = torch.optim.Adam(medium.parameters(), lr=cfg["lr_medium"])

    state = run.load(map_location="cuda")
    if state is None:
        params, opts, sched = make_params_and_optimizers(init_params(scene, cfg), scene, cfg)
        strat_state = strategy.initialize_state(scene_scale=scene.scene_scale)
        start = 0
    else:
        params, opts, sched = make_params_and_optimizers({k: v.cuda() for k, v in state["params"].items()}, scene, cfg)
        for k in opts:
            opts[k].load_state_dict(state["optimizers"][k])
        sched.load_state_dict(state["scheduler"])
        strat_state = state["strategy"]
        medium.load_state_dict(state["medium"]); opt_med.load_state_dict(state["opt_medium"])
        start = state["iteration"] + 1
    strategy.check_sanity(params, opts)

    def snapshot():
        return {"params": {k: v.detach() for k, v in params.items()},
                "optimizers": {k: o.state_dict() for k, o in opts.items()},
                "scheduler": sched.state_dict(), "strategy": strat_state,
                "medium": medium.state_dict(), "opt_medium": opt_med.state_dict()}

    eval_every = cfg.get("eval_every", 0)
    curve_path = os.path.join(run.dir, "eval_curve.csv")
    train_probe = scene.train_idx[:: max(1, len(scene.train_idx) // 4)][:4]
    t0, train_ids = time.time(), scene.train_idx
    order = np.random.permutation(train_ids)
    for it in range(start, cfg["iters"]):
        i = int(order[it % len(order)])
        if it % len(order) == len(order) - 1:
            order = np.random.permutation(train_ids)
        use_med = it >= cfg["medium_start"]
        sh_deg = min(it // cfg["sh_degree_interval"], cfg["sh_degree"])
        J, d, a, info = render_rgbd(params, scene.viewmats[i], scene.K, scene.width, scene.height, sh_deg)
        I, _, _ = compose(J, d, a, medium, z_far, use_med)
        gt = scene.image(i)
        l1 = (I - gt).abs().mean()
        s = ssim(I.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - cfg["ssim_lambda"]) * l1 + cfg["ssim_lambda"] * (1 - s)

        strategy.step_pre_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        if use_med:
            opt_med.step()
        opt_med.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info, packed=False)
        if cfg.get("max_gaussians") and len(params["means"]) > cfg["max_gaussians"] and strategy.refine_stop_iter > it:
            strategy.refine_stop_iter = it
            print(f"   densification stopped at iter {it}: {len(params['means'])} Gaussians")

        bd, bb, binf = medium.values()
        run.log(it, {"loss": loss.item(), "num_gs": len(params["means"]),
                     "beta_d_r": bd[0].item(), "beta_d_g": bd[1].item(), "beta_d_b": bd[2].item(),
                     "beta_b_r": bb[0].item(), "beta_b_g": bb[1].item(), "beta_b_b": bb[2].item(),
                     "binf_r": binf[0].item(), "binf_g": binf[1].item(), "binf_b": binf[2].item()}, every=100)
        if eval_every and (it + 1) % eval_every == 0:
            te = quick_psnr(params, medium, scene, scene.test_idx, sh_deg, z_far, use_med)
            tr = quick_psnr(params, medium, scene, train_probe, sh_deg, z_far, use_med)
            new = not os.path.exists(curve_path)
            with open(curve_path, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["iteration", "test_psnr", "train_psnr", "num_gs"])
                w.writerow([it + 1, round(te, 3), round(tr, 3), len(params["means"])])
            print(f"   eval @ {it + 1}: test PSNR {te:.2f} | train PSNR {tr:.2f}")
        if it % 1000 == 0:
            print(f"iter {it:6d}  loss {loss.item():.4f}  gaussians {len(params['means']):8d}  "
                  f"medium {'on ' if use_med else 'off'}  beta_D {[round(x, 3) for x in bd.tolist()]}  "
                  f"B_inf {[round(x, 3) for x in binf.tolist()]}")
        run.maybe_save(it, snapshot)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda()
    mean, rows = evaluate(params, medium, scene, cfg, z_far, os.path.join(run.dir, "test_renders"), lpips_fn)
    with open(os.path.join(run.dir, "test_per_image.json"), "w") as f:
        json.dump(rows, f, indent=1)
    if cfg.get("save_model", False):
        torch.save({"params": {k: v.detach().cpu() for k, v in params.items()},
                "medium": medium.state_dict()}, os.path.join(run.dir, "model_final.pt"))
    bd, bb, binf = medium.values()
    results = {**{k: round(v, 4) for k, v in mean.items()}, "num_gaussians": len(params["means"]),
               "beta_D": [round(x, 4) for x in bd.tolist()], "beta_B": [round(x, 4) for x in bb.tolist()],
               "B_inf": [round(x, 4) for x in binf.tolist()],
               "minutes_this_session": round((time.time() - t0) / 60, 1)}
    run.finish(results, keep_final_checkpoint=False)
    return results
