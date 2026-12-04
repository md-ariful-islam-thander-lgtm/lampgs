"""LampGS v1.6: 3DGS + co-moving lamp + water with shared attenuation (+ optional diagnostics).

Per Gaussian i (camera frame):   c_i = reflectance_i * E_i
  E_i = L * Phi(theta_i) * shade_i * exp(-beta_D * (dL_i + r_i)) / (tau + dL_i^2)  +  A * exp(-beta_D * r_i)
Per pixel: lamp-driven single scattering along the camera ray + ambient haze (B_inf).
Image (linear) = gain_frame * (alpha-composited c_i + B), converted to sRGB for loss/metrics.
Options: sh_res_degree=1 (view-dependent reflectance), frame_gain (per-frame camera exposure),
use_cosine, ambient (sunlit scenes). Results are written first; only a few JPEG panels are saved.
"""
import os, time, json, csv, math
import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image
from gsplat import rasterization
from gsplat.strategy import DefaultStrategy

from lampgs.resume import Run, seed_everything
from lampgs.data import Scene
from lampgs.losses import ssim, psnr
from lampgs.train_3dgs import DEFAULT_CONFIG as BASE_CONFIG, knn_mean_dist

LAMP_CONFIG = dict(BASE_CONFIG, method="lampgs", medium_start=3000, cos_ramp=(3000, 6000),
                   lr_albedo=5e-3, lr_lamp=1e-2, bs_samples=16, bs_down=4, z_far_factor=10.0,
                   use_cosine=True, use_backscatter=True, shared_beta=True, save_model=False,
                   ambient=False, auto_exposure=True, sh_res_degree=0, lr_shres=1e-3,
                   frame_gain=False, lr_gain=1e-2, gain_reg=1.0, n_save_renders=5,
                   res_map=False, res_grid=(9, 16), res_tv=0.01, res_l2=0.001, lr_res=1e-2,
                   cam_response=False, lr_gamma=5e-3,
                   free_color=False, free_init=-6.0, free_reg=0.05, lr_free=2.5e-3,
                   lamp_pos_init=None, lamp_axis_init=None, fix_lamp_pose=False,
                   light_model="lamp", falloff="lorentzian", no_medium=False, lr_field=1e-3, field_hidden=64)
C1 = 0.4886025119029199


def srgb_to_linear(x):
    return torch.where(x <= 0.04045, x / 12.92, ((x + 0.055) / 1.055) ** 2.4)


def linear_to_srgb(x):
    x = x.clamp(1e-8, 1)
    return torch.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)


def inv_softplus(x):
    x = torch.as_tensor(x, dtype=torch.float32)
    return x + torch.log(-torch.expm1(-x))


class LampWater(torch.nn.Module):
    """Lamp (camera frame) + water parameters (+ optional per-frame gain), all per scene."""
    def __init__(self, med_depth, n_frames, res_grid=(9, 16), light_model="lamp", falloff="lorentzian",
                 field_hidden=64):
        super().__init__()
        self.use_ambient = 1.0
        self.log_L = torch.nn.Parameter(torch.full((3,), math.log((0.5 + med_depth ** 2) / 0.5)))
        self.raw_tau = torch.nn.Parameter(inv_softplus(0.5))
        self.log_s = torch.nn.Parameter(torch.tensor(math.log(0.3)))
        self.lamp_pos = torch.nn.Parameter(torch.zeros(3))
        self.lamp_axis = torch.nn.Parameter(torch.tensor([0.0, 0.0, 1.0]))
        self.raw_beta_d = torch.nn.Parameter(inv_softplus(torch.full((3,), 0.02)))
        self.raw_beta_b = torch.nn.Parameter(inv_softplus(torch.full((3,), 0.02)))
        self.raw_b = torch.nn.Parameter(inv_softplus(torch.full((3,), 0.01)))
        self.raw_binf = torch.nn.Parameter(torch.full((3,), -4.0))
        self.raw_A = torch.nn.Parameter(inv_softplus(torch.full((3,), 0.005)))
        self.log_gain = torch.nn.Parameter(torch.zeros(n_frames))
        self.res_map = torch.nn.Parameter(torch.zeros(3, res_grid[0], res_grid[1]))   # camera-fixed beam residual
        self.log_gamma = torch.nn.Parameter(torch.zeros(3))                            # camera response
        self.raw_beta_l = torch.nn.Parameter(inv_softplus(torch.full((3,), 0.02)))     # lamp-path beta (ablation)
        self.shared_beta, self.med = True, med_depth
        self.inv_sq = falloff == "inverse_square"
        self.rif = light_model == "rif"
        self.field = LightField(field_hidden) if self.rif else None

    def values(self):
        tau = torch.full_like(self.raw_tau, 1e-3) if self.inv_sq else F.softplus(self.raw_tau)
        return dict(L=torch.exp(self.log_L), tau=tau, s=torch.exp(self.log_s),
                    pos=self.lamp_pos, axis=F.normalize(self.lamp_axis, dim=0),
                    beta_d=F.softplus(self.raw_beta_d), beta_b=F.softplus(self.raw_beta_b),
                    beta_l=F.softplus(self.raw_beta_l),
                    b=F.softplus(self.raw_b), binf=torch.sigmoid(self.raw_binf) * self.use_ambient,
                    A=F.softplus(self.raw_A) * self.use_ambient)

    def lamp_groups(self):
        return [self.log_L], [self.raw_tau, self.log_s, self.lamp_pos, self.lamp_axis], \
               [self.raw_beta_d, self.raw_beta_b, self.raw_b, self.raw_binf, self.raw_A, self.raw_beta_l], [self.log_gain], \
               [self.res_map], [self.log_gamma]


class LightField(torch.nn.Module):
    """RIF-style non-parametric light field in camera coordinates: (ray direction, distance) -> RGB irradiance."""
    def __init__(self, hidden=64, n_freq=4):
        super().__init__()
        self.n_freq = n_freq
        self.net = torch.nn.Sequential(torch.nn.Linear(4 + 8 * n_freq, hidden), torch.nn.ReLU(),
                                       torch.nn.Linear(hidden, hidden), torch.nn.ReLU(), torch.nn.Linear(hidden, 3))
        torch.nn.init.zeros_(self.net[-1].weight); torch.nn.init.zeros_(self.net[-1].bias)

    def forward(self, dirs, dist):
        x = torch.cat([dirs, torch.log(dist.clamp_min(1e-3))], -1)
        xf = x[..., None] * ((2.0 ** torch.arange(self.n_freq, device=x.device)) * math.pi)
        h = torch.cat([x, torch.sin(xf).flatten(-2), torch.cos(xf).flatten(-2)], -1)
        return torch.exp(self.net(h).clamp(-8, 8))


def beam(cos_theta, s):
    eps = 0.02
    return eps + (1 - eps) * torch.exp(-(1 - cos_theta.clamp(-1, 1)) / s)


def quat_to_rot(q):
    q = F.normalize(q, dim=-1)
    w, x, y, z = q.unbind(-1)
    return torch.stack([1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y),
                        2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x),
                        2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)], -1).view(-1, 3, 3)


def reflectance(params, viewmat):
    a = params["albedo"]
    if "shres" in params:
        R, t = viewmat[:3, :3], viewmat[:3, 3]
        cam = -R.T @ t
        dv = F.normalize(params["means"] - cam, dim=-1)
        Y = C1 * torch.stack([-dv[:, 1], dv[:, 2], -dv[:, 0]], -1)          # degree-1 SH basis
        a = a + (params["shres"] * Y[:, :, None]).sum(1)
    return torch.sigmoid(a)


def gaussian_colors(params, lw, viewmat, cos_w, water_on):
    v = lw.values()
    R, t = viewmat[:3, :3], viewmat[:3, 3]
    pc = params["means"] @ R.T + t
    r = pc.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    toL = v["pos"] - pc
    dL = toL.norm(dim=-1, keepdim=True).clamp_min(1e-4)
    w = toL / dL
    phi = beam(((-w) * v["axis"]).sum(-1, keepdim=True), v["s"])
    if cos_w > 0:
        rot = quat_to_rot(params["quats"])
        idx = params["scales"].argmin(-1)
        n_world = rot.gather(2, idx.view(-1, 1, 1).expand(-1, 3, 1)).squeeze(-1)
        shade = (1 - cos_w) + cos_w * (n_world @ R.T * w).sum(-1, keepdim=True).abs()
    else:
        shade = 1.0
    bd = v["beta_d"] if water_on else torch.zeros_like(v["beta_d"])
    if lw.rif:                      # RIF-style: free light field in camera coords; water only on the camera path
        E = v["L"] * lw.field(pc / r, r / lw.med) * torch.exp(-bd * r)
    else:
        bl = bd if lw.shared_beta else (v["beta_l"] if water_on else torch.zeros_like(bd))
        E = v["L"] * phi * shade * torch.exp(-bl * dL - bd * r) / (v["tau"] + dL ** 2) + v["A"] * torch.exp(-bd * r)
    c = reflectance(params, viewmat) * E
    if "qres" in params:                       # small free (non-lamp) colour per Gaussian
        c = c + F.softplus(params["qres"])
    return c


def backscatter(lw, depth, alpha, K, W, H, z_far, cfg, water_on):
    if not water_on:
        return torch.zeros(H, W, 3, device=depth.device)
    v = lw.values()
    ds = cfg["bs_down"]
    h, w = max(1, H // ds), max(1, W // ds)
    z = (alpha * depth + (1 - alpha) * z_far).permute(2, 0, 1)[None]
    z = F.interpolate(z, size=(h, w), mode="area")[0, 0]
    ys, xs = torch.meshgrid(torch.arange(h, device=z.device), torch.arange(w, device=z.device), indexing="ij")
    u = (xs + 0.5) * W / w; vv = (ys + 0.5) * H / h
    d = torch.stack([(u - K[0, 2]) / K[0, 0], (vv - K[1, 2]) / K[1, 1], torch.ones_like(u)], -1)
    dn = d.norm(dim=-1, keepdim=True)
    M = cfg["bs_samples"]
    tm = (torch.arange(M, device=z.device) + 0.5) / M
    zt = z[None] * tm[:, None, None]
    p = zt[..., None] * d[None]
    rm = zt[..., None] * dn[None]
    toP = p - v["pos"]
    dL = toP.norm(dim=-1, keepdim=True).clamp_min(1e-3)
    phi = beam(((toP / dL) * v["axis"]).sum(-1, keepdim=True), v["s"])
    dr = (z[..., None] * dn / M)[None]
    contrib = v["b"] * v["L"] * phi * torch.exp(-v["beta_b"] * (dL + rm)) / (v["tau"] + dL ** 2) * dr
    B = (0.0 if lw.rif else contrib.sum(0)) + v["binf"] * (1 - torch.exp(-v["beta_b"] * z[..., None] * dn))
    B = F.interpolate(B.permute(2, 0, 1)[None], size=(H, W), mode="bilinear", align_corners=False)[0]
    return B.permute(1, 2, 0)


def render_colors(params, colors, viewmat, K, W, H):
    out, _, _ = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H, packed=False)
    return out[0]


@torch.no_grad()
def free_fraction(params, lw, scene, z_far, cfg):
    """Share of rendered (linear) brightness that comes from the free colour term."""
    if "qres" not in params:
        return 0.0
    cw = 1.0 if cfg["use_cosine"] else 0.0
    fr = []
    for i in scene.test_idx:
        I, _, _, _, _ = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg, cw, True)
        Q = render_colors(params, F.softplus(params["qres"]), scene.viewmats[i], scene.K, scene.width, scene.height)
        fr.append(float(Q.mean() / I.mean().clamp_min(1e-8)))
    return round(float(np.mean(fr)), 4)


def render(params, lw, viewmat, K, W, H, z_far, cfg, cos_w, water_on, albedo_only=False, gain=None):
    colors = torch.sigmoid(params["albedo"]) if albedo_only else gaussian_colors(params, lw, viewmat, cos_w, water_on)
    out, alpha, info = rasterization(
        means=params["means"], quats=params["quats"], scales=torch.exp(params["scales"]),
        opacities=torch.sigmoid(params["opacities"]), colors=colors,
        viewmats=viewmat[None], Ks=K[None], width=W, height=H, packed=False, render_mode="RGB+ED")
    D, depth, a = out[0, ..., :3], out[0, ..., 3:4], alpha[0]
    if albedo_only:
        return D, depth, a, info, None
    if cfg["res_map"] and water_on:
        m = F.interpolate(lw.res_map[None], size=(H, W), mode="bilinear", align_corners=True)[0]
        D = D * torch.exp(m.clamp(-2, 2)).permute(1, 2, 0)
    Bs = backscatter(lw, depth, a, K, W, H, z_far, cfg, water_on) if cfg["use_backscatter"] else torch.zeros_like(D)
    I = D + Bs
    if gain is not None:
        I = I * gain
    return I, depth, a, info, Bs


def to_display(I, lw, cfg):
    """Linear image -> display values (sRGB, optionally with a learned per-channel camera response)."""
    x = linear_to_srgb(I)
    if cfg["cam_response"]:
        x = x.clamp_min(1e-6) ** torch.exp(lw.log_gamma)
    return x


def frame_gain(lw, i, scene, cfg):
    """Per-frame exposure. Test frames use the mean of their neighbouring training frames."""
    if not cfg["frame_gain"]:
        return None
    if i in scene.train_set:
        return torch.exp(lw.log_gain[i])
    nb = [j for j in (i - 1, i + 1) if j in scene.train_set]
    return torch.exp(torch.stack([lw.log_gain[j] for j in nb]).mean()) if nb else torch.ones((), device=lw.log_gain.device)


def init_params(scene, cfg):
    pts, rgb = scene.points, scene.points_rgb
    n = len(pts)
    dist = knn_mean_dist(pts).clamp_min(1e-7)
    alb = srgb_to_linear(rgb).clamp(0.02, 0.98)
    p = {"means": pts.clone(), "scales": torch.log(dist)[:, None].repeat(1, 3),
         "quats": torch.rand(n, 4, device=pts.device),
         "opacities": torch.logit(torch.full((n,), 0.1, device=pts.device)), "albedo": torch.logit(alb)}
    if cfg["sh_res_degree"] >= 1:
        p["shres"] = torch.zeros(n, 3, 3, device=pts.device)
    if cfg["free_color"]:
        p["qres"] = torch.full((n, 3), float(cfg["free_init"]), device=pts.device)
    return p


def make_opts(tensors, scene, cfg):
    params = torch.nn.ParameterDict({k: torch.nn.Parameter(v) for k, v in tensors.items()})
    lrs = {"means": cfg["lr_means"] * scene.scene_scale, "scales": cfg["lr_scales"], "quats": cfg["lr_quats"],
           "opacities": cfg["lr_opacities"], "albedo": cfg["lr_albedo"], "shres": cfg["lr_shres"],
           "qres": cfg["lr_free"]}
    opts = {k: torch.optim.Adam([{"params": params[k], "lr": lrs[k], "name": k}], eps=1e-15) for k in params}
    sched = torch.optim.lr_scheduler.ExponentialLR(opts["means"], gamma=0.01 ** (1.0 / cfg["iters"]))
    return params, opts, sched


def median_depth(scene):
    v = scene.viewmats[scene.train_idx]
    p = torch.cat([scene.points, torch.ones_like(scene.points[:, :1])], 1)
    z = torch.einsum("vij,nj->vni", v, p)[..., 2]
    return float(z[z > 0].median())


def cos_weight(it, cfg):
    if not cfg["use_cosine"]:
        return 0.0
    a, b = cfg["cos_ramp"]
    return float(min(max((it - a) / max(b - a, 1), 0.0), 1.0))


@torch.no_grad()
def quick_psnr(params, lw, scene, ids, z_far, cfg, cos_w, water_on):
    vals = []
    for i in ids:
        I, _, _, _, _ = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg,
                               cos_w, water_on, gain=frame_gain(lw, i, scene, cfg))
        vals.append(psnr(to_display(I, lw, cfg), scene.image(i)).item())
    return float(np.mean(vals))


@torch.no_grad()
def evaluate(params, lw, scene, z_far, cfg, lpips_fn):
    rows = []
    cw = 1.0 if cfg["use_cosine"] else 0.0
    for i in scene.test_idx:
        I, _, _, _, _ = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg,
                               cw, True, gain=frame_gain(lw, i, scene, cfg))
        p, g = to_display(I, lw, cfg).permute(2, 0, 1)[None], scene.image(i).permute(2, 0, 1)[None]
        rows.append({"name": scene.names[i], "psnr": psnr(p, g).item(), "ssim": ssim(p, g).item(),
                     "lpips": lpips_fn(p * 2 - 1, g * 2 - 1).item()})
    mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != "name"}
    return mean, rows


@torch.no_grad()
def save_panels(params, lw, scene, z_far, cfg, out_dir):
    os.makedirs(out_dir, exist_ok=True)
    cw = 1.0 if cfg["use_cosine"] else 0.0
    for i in scene.test_idx[: cfg["n_save_renders"]]:
        I, d, _, _, Bs = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg,
                                cw, True, gain=frame_gain(lw, i, scene, cfg))
        J, _, _, _, _ = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg,
                               0, False, albedo_only=True)
        dv = (d / (d.max() + 1e-6)).repeat(1, 1, 3)
        panel = torch.cat([scene.image(i), to_display(I, lw, cfg), linear_to_srgb(J), dv,
                           linear_to_srgb(Bs * 4).clamp(0, 1)], 1).mul(255).byte().cpu().numpy()
        Image.fromarray(panel).save(os.path.join(
            out_dir, f"{os.path.splitext(scene.names[i])[0]}_gt_render_albedo_depth_backscatter.jpg"), quality=88)


def lamp_report(lw, cfg):
    with torch.no_grad():
        v = lw.values()
        out = {k: ([round(float(e), 5) for e in x.flatten().tolist()] if x.numel() > 1 else round(float(x), 5))
               for k, x in v.items()}
        if cfg["cam_response"]:
            out["gamma"] = [round(float(e), 4) for e in torch.exp(lw.log_gamma).tolist()]
        if cfg["res_map"]:
            out["res_map_absmean"] = round(float(lw.res_map.abs().mean()), 4)
            out["res_map_range"] = [round(float(lw.res_map.min()), 3), round(float(lw.res_map.max()), 3)]
        if cfg["frame_gain"]:
            g = lw.log_gain.detach()
            out["gain_log_std"] = round(float(g.std()), 4)
            out["gain_log_range"] = [round(float(g.min()), 4), round(float(g.max()), 4)]
    return out


def train(cfg, data_dir, runs_dir, run_name=None):
    cfg = {**LAMP_CONFIG, **cfg}
    run_name = run_name or f"{cfg['method']}_{cfg['scene']}_s{cfg['seed']}_{cfg['iters'] // 1000}k"
    run = Run(runs_dir, run_name, cfg, every_iters=cfg["save_every_iters"],
              every_minutes=cfg["save_every_minutes"], keep_last=cfg.get("keep_last", 1))
    if run.is_done():
        print("Already finished:", run.done_info()["results"])
        return run.done_info()["results"]

    seed_everything(cfg["seed"])
    scene = Scene(os.path.join(data_dir, cfg["scene"]), cfg["max_width"], cfg["test_every"])
    scene.train_set = set(scene.train_idx)
    med = median_depth(scene)
    z_far = cfg["z_far_factor"] * med
    print(f"Scene {cfg['scene']}: {len(scene.train_idx)} train / {len(scene.test_idx)} test, "
          f"{scene.width}x{scene.height}, median depth {med:.2f}, z_far {z_far:.1f}")

    strategy = DefaultStrategy(refine_start_iter=cfg["refine_start"], refine_stop_iter=cfg["refine_stop"],
                               refine_every=cfg["refine_every"], reset_every=cfg["reset_every"],
                               grow_grad2d=cfg.get("grow_grad2d", 0.0002), verbose=False)
    lw = LampWater(med, len(scene.names), tuple(cfg["res_grid"]), cfg["light_model"], cfg["falloff"],
                   cfg["field_hidden"]).cuda(); lw.use_ambient = 1.0 if cfg["ambient"] else 0.0
    lw.shared_beta = cfg["shared_beta"]
    if cfg.get("b_init") is not None:                       # v1.7: optional backscatter-strength init
        lw.raw_b.data.copy_(inv_softplus(torch.full((3,), float(cfg["b_init"]))).to(lw.raw_b.device))
    if lw.rif:
        lw.use_ambient = 1.0        # RIF-style: haze term B_inf instead of lamp-driven backscatter
    if cfg["no_medium"]:            # ablation: lamp only, no water (all water coefficients fixed to ~0)
        with torch.no_grad():
            for q in (lw.raw_beta_d, lw.raw_beta_b, lw.raw_b, lw.raw_beta_l):
                q.fill_(-20.0)
        for q in (lw.raw_beta_d, lw.raw_beta_b, lw.raw_b, lw.raw_beta_l):
            q.requires_grad_(False)
    if cfg.get("lamp_pos_init") is not None:              # known lamp mounting (e.g. from rig specs)
        with torch.no_grad():
            lw.lamp_pos.copy_(torch.tensor(cfg["lamp_pos_init"], dtype=torch.float32))
            lw.lamp_axis.copy_(F.normalize(torch.tensor(cfg["lamp_axis_init"], dtype=torch.float32), dim=0))
    if cfg.get("fix_lamp_pose"):
        lw.lamp_pos.requires_grad_(False); lw.lamp_axis.requires_grad_(False)
    g_power, g_geom, g_water, g_gain, g_res, g_gamma = lw.lamp_groups()
    opt_power = torch.optim.Adam(g_power, lr=cfg["lr_lamp"])
    opt_geom = torch.optim.Adam(g_geom, lr=cfg["lr_lamp"])
    opt_water = torch.optim.Adam(g_water, lr=cfg["lr_lamp"])
    opt_gain = torch.optim.Adam(g_gain, lr=cfg["lr_gain"])
    opt_res = torch.optim.Adam(g_res, lr=cfg["lr_res"])
    opt_gamma = torch.optim.Adam(g_gamma, lr=cfg["lr_gamma"])
    lamp_opts = [opt_power, opt_geom, opt_water, opt_gain, opt_res, opt_gamma]
    if lw.rif:
        lamp_opts.append(torch.optim.Adam(lw.field.parameters(), lr=cfg["lr_field"]))

    state = run.load(map_location="cuda")
    if state is None:
        params, opts, sched = make_opts(init_params(scene, cfg), scene, cfg)
        strat_state = strategy.initialize_state(scene_scale=scene.scene_scale)
        start = 0
        if cfg["auto_exposure"]:
            with torch.no_grad():
                ids = scene.train_idx[::max(1, len(scene.train_idx) // 8)][:8]
                num = den = 0.0
                for j in ids:
                    I0, _, _, _, _ = render(params, lw, scene.viewmats[j], scene.K, scene.width, scene.height,
                                            z_far, cfg, 0.0, False)
                    num += srgb_to_linear(scene.image(j)).mean().item(); den += I0.mean().item()
                lw.log_L.add_(math.log(max(num, 1e-6) / max(den, 1e-6)))
            print(f"auto exposure: lamp power scaled by {num / max(den, 1e-6):.3f}")
    else:
        params, opts, sched = make_opts({k: v.cuda() for k, v in state["params"].items()}, scene, cfg)
        for k in opts:
            opts[k].load_state_dict(state["optimizers"][k])
        sched.load_state_dict(state["scheduler"]); strat_state = state["strategy"]
        lw.load_state_dict({k: v.cuda() for k, v in state["lamp"].items()})
        for o, s in zip(lamp_opts, state["lamp_opts"]):
            o.load_state_dict(s)
        start = state["iteration"] + 1
    strategy.check_sanity(params, opts)

    def snapshot():
        return {"params": {k: v.detach() for k, v in params.items()},
                "optimizers": {k: o.state_dict() for k, o in opts.items()},
                "scheduler": sched.state_dict(), "strategy": strat_state,
                "lamp": lw.state_dict(), "lamp_opts": [o.state_dict() for o in lamp_opts]}

    curve = os.path.join(run.dir, "eval_curve.csv")
    probe = scene.train_idx[:: max(1, len(scene.train_idx) // 4)][:4]
    t0, train_ids = time.time(), scene.train_idx
    order = np.random.permutation(train_ids)
    for it in range(start, cfg["iters"]):
        i = int(order[it % len(order)])
        if it % len(order) == len(order) - 1:
            order = np.random.permutation(train_ids)
        water_on = it >= cfg["medium_start"]
        cw = cos_weight(it, cfg)
        I, d, a, info, _ = render(params, lw, scene.viewmats[i], scene.K, scene.width, scene.height, z_far, cfg,
                                  cw, water_on, gain=frame_gain(lw, i, scene, cfg))
        pred, gt = to_display(I, lw, cfg), scene.image(i)
        l1 = (pred - gt).abs().mean()
        s = ssim(pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None])
        loss = (1 - cfg["ssim_lambda"]) * l1 + cfg["ssim_lambda"] * (1 - s)
        if cfg["frame_gain"]:
            loss = loss + cfg["gain_reg"] * lw.log_gain[scene.train_idx].mean() ** 2
        if cfg["res_map"] and water_on:
            rm = lw.res_map
            tv = (rm[:, 1:, :] - rm[:, :-1, :]).abs().mean() + (rm[:, :, 1:] - rm[:, :, :-1]).abs().mean()
            loss = loss + cfg["res_tv"] * tv + cfg["res_l2"] * (rm ** 2).mean()

        if cfg["free_color"]:
            loss = loss + cfg["free_reg"] * F.softplus(params["qres"]).mean()
        strategy.step_pre_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info)
        loss.backward()
        for o in opts.values():
            o.step(); o.zero_grad(set_to_none=True)
        opt_power.step()
        if lw.rif:
            lamp_opts[-1].step()
        if cfg["frame_gain"]:
            opt_gain.step()
        if water_on:
            opt_geom.step(); opt_water.step()
            if cfg["res_map"]:
                opt_res.step()
            if cfg["cam_response"]:
                opt_gamma.step()
        for o in lamp_opts:
            o.zero_grad(set_to_none=True)
        sched.step()
        strategy.step_post_backward(params=params, optimizers=opts, state=strat_state, step=it, info=info,
                                    packed=False)
        if cfg.get("max_gaussians") and len(params["means"]) > cfg["max_gaussians"] and strategy.refine_stop_iter > it:
            strategy.refine_stop_iter = it
            print(f"   densification stopped at iter {it}: {len(params['means'])} Gaussians")

        if it % 100 == 0:
            v = lw.values()
            run.log(it, {"loss": loss.item(), "num_gs": len(params["means"]),
                         **{f"beta_d_{c}": v["beta_d"][j].item() for j, c in enumerate("rgb")},
                         **{f"beta_b_{c}": v["beta_b"][j].item() for j, c in enumerate("rgb")},
                         "tau": v["tau"].item(), "s": v["s"].item(),
                         "lamp_x": v["pos"][0].item(), "lamp_y": v["pos"][1].item(), "lamp_z": v["pos"][2].item()},
                    every=100)
        if cfg.get("eval_every") and (it + 1) % cfg["eval_every"] == 0:
            te = quick_psnr(params, lw, scene, scene.test_idx, z_far, cfg, cw, water_on)
            tr = quick_psnr(params, lw, scene, probe, z_far, cfg, cw, water_on)
            new = not os.path.exists(curve)
            with open(curve, "a", newline="") as f:
                w = csv.writer(f)
                if new:
                    w.writerow(["iteration", "test_psnr", "train_psnr", "num_gs"])
                w.writerow([it + 1, round(te, 3), round(tr, 3), len(params["means"])])
            print(f"   eval @ {it + 1}: test PSNR {te:.2f} | train PSNR {tr:.2f}")
        if it % 1000 == 0:
            v = lw.values()
            print(f"iter {it:6d} loss {loss.item():.4f} gs {len(params['means']):8d} "
                  f"beta_D {[round(x, 3) for x in v['beta_d'].tolist()]} "
                  f"lamp_pos {[round(x, 2) for x in v['pos'].tolist()]} tau {v['tau'].item():.2f} "
                  f"s {v['s'].item():.3f} cos_w {cw:.2f}")
        run.maybe_save(it, snapshot)

    import lpips
    lpips_fn = lpips.LPIPS(net="alex", verbose=False).cuda()
    mean, rows = evaluate(params, lw, scene, z_far, cfg, lpips_fn)
    results = {**{k: round(v, 4) for k, v in mean.items()}, "num_gaussians": len(params["means"]),
               "free_fraction": free_fraction(params, lw, scene, z_far, cfg),
               "lamp_water": lamp_report(lw, cfg), "minutes_this_session": round((time.time() - t0) / 60, 1)}
    run.finish(results, keep_final_checkpoint=False)                 # 1) small result file FIRST
    with open(os.path.join(run.dir, "test_per_image.json"), "w") as f:   # 2) small details
        json.dump(rows, f, indent=1)
    save_panels(params, lw, scene, z_far, cfg, os.path.join(run.dir, "test_renders"))   # 3) a few JPEGs
    if cfg["save_model"]:
        torch.save({"params": {k: v.detach().half().cpu() for k, v in params.items()},
                    "lamp": lw.state_dict()}, os.path.join(run.dir, "model_final_fp16.pt"))
    return results
