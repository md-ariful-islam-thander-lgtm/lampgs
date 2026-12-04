"""LampSim: physically based (Mitsuba 3, volumetric path tracing) underwater scenes lit by co-moving lamps.

Geometry is procedural (seafloor heightfield + a textured chimney + rocks) so the benchmark needs no downloads.
Everything the method should recover is known: water sigma_t / albedo, lamp offset/axis/power, poses, depth.
Camera convention written to cameras.json: OpenCV (x right, y down, z forward), world-to-camera R, t.
"""
import os, json, struct, math
import numpy as np
from PIL import Image


# ----------------------------------------------------------------------------- procedural content
def fractal_noise(n, seed, octaves=6, persistence=0.5):
    rng = np.random.default_rng(seed)
    out = np.zeros((n, n))
    amp, tot = 1.0, 0.0
    for o in range(octaves):
        k = 2 ** (o + 2)
        g = rng.standard_normal((k + 1, k + 1))
        xs = np.linspace(0, k, n)
        x0 = np.floor(xs).astype(int).clip(0, k - 1); fx = xs - x0
        fx = fx * fx * (3 - 2 * fx)
        a = g[x0][:, x0] * (1 - fx)[None, :] + g[x0][:, x0 + 1] * fx[None, :]
        b = g[x0 + 1][:, x0] * (1 - fx)[None, :] + g[x0 + 1][:, x0 + 1] * fx[None, :]
        out += amp * (a * (1 - fx)[:, None] + b * fx[:, None]); tot += amp; amp *= persistence
    return out / tot


def make_texture(path, seed, kind="floor", size=1024):
    """Colour texture (reflectance): sediment/rock/bacterial-mat patterns with fine detail for 3DGS/SfM."""
    n1 = fractal_noise(size, seed, 7, 0.55); n2 = fractal_noise(size, seed + 1, 5, 0.6)
    n3 = fractal_noise(size, seed + 2, 8, 0.7)
    if kind == "floor":
        base = np.stack([0.45 + 0.15 * n1, 0.40 + 0.12 * n1, 0.30 + 0.10 * n1], -1)
        mats = (n2 > 0.35)[..., None] * np.array([0.35, 0.40, 0.35])          # pale bacterial mats
        dark = (n2 < -0.4)[..., None] * np.array([-0.25, -0.22, -0.18])       # dark basalt
        tex = base + mats + dark + 0.08 * n3[..., None]
    else:                                                                        # chimney / rocks
        base = np.stack([0.50 + 0.18 * n1, 0.36 + 0.12 * n1, 0.26 + 0.10 * n1], -1)   # rusty brown
        white = (n2 > 0.25)[..., None] * np.array([0.30, 0.38, 0.40])
        tex = base + white + 0.10 * n3[..., None]
    tex = np.clip(tex, 0.03, 0.95)
    Image.fromarray((tex * 255).astype(np.uint8)).save(path)
    return tex


def terrain_mesh(size_m=30.0, n=160, seed=0, amp=1.2):
    h = fractal_noise(n, seed, 6, 0.5) * amp
    xs = np.linspace(-size_m / 2, size_m / 2, n)
    X, Y = np.meshgrid(xs, xs, indexing="xy")
    V = np.stack([X, Y, h], -1).reshape(-1, 3)
    uv = np.stack(np.meshgrid(np.linspace(0, 6, n), np.linspace(0, 6, n), indexing="xy"), -1).reshape(-1, 2)
    idx = np.arange(n * n).reshape(n, n)
    a, b, c, d = idx[:-1, :-1], idx[:-1, 1:], idx[1:, :-1], idx[1:, 1:]
    F = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    return V, uv, F, h


def column_mesh(center, height, radius, seed, nu=96, nv=64, bump=0.25):
    """Irregular vent chimney: a bumpy cylinder (closed at the top)."""
    rng = np.random.default_rng(seed)
    noise = fractal_noise(max(nu, nv), seed, 5, 0.6)[:nv, :nu]
    u = np.linspace(0, 2 * np.pi, nu, endpoint=False); v = np.linspace(0, 1, nv)
    U, Vv = np.meshgrid(u, v, indexing="xy")
    taper = 1.0 - 0.35 * Vv
    r = radius * taper * (1 + bump * noise)
    P = np.stack([center[0] + r * np.cos(U), center[1] + r * np.sin(U), center[2] + height * Vv], -1).reshape(-1, 3)
    uv = np.stack([U / (2 * np.pi) * 3, Vv * 4], -1).reshape(-1, 2)
    idx = np.arange(nv * nu).reshape(nv, nu)
    a, b = idx[:-1, :], np.roll(idx[:-1, :], -1, axis=1)
    c, d = idx[1:, :], np.roll(idx[1:, :], -1, axis=1)
    F = np.concatenate([np.stack([a, b, d], -1).reshape(-1, 3), np.stack([a, d, c], -1).reshape(-1, 3)])
    top = len(P); P = np.vstack([P, [center[0], center[1], center[2] + height * 1.02]])
    uv = np.vstack([uv, [0.5, 0.5]])
    ring = idx[-1]
    F = np.vstack([F, np.stack([ring, np.roll(ring, -1), np.full(nu, top)], -1)])
    return P, uv, F


def rock_mesh(center, radius, seed, n=40, bump=0.35):
    noise = fractal_noise(n * 2, seed, 4, 0.6)[:n, : 2 * n]
    th = np.linspace(0, np.pi, n); ph = np.linspace(0, 2 * np.pi, 2 * n, endpoint=False)
    TH, PH = np.meshgrid(th, ph, indexing="ij")
    r = radius * (1 + bump * noise)
    P = np.stack([center[0] + r * np.sin(TH) * np.cos(PH),
                  center[1] + r * np.sin(TH) * np.sin(PH),
                  center[2] + 0.6 * r * np.cos(TH)], -1).reshape(-1, 3)
    uv = np.stack([PH / (2 * np.pi) * 2, TH / np.pi * 2], -1).reshape(-1, 2)
    idx = np.arange(n * 2 * n).reshape(n, 2 * n)
    a, b = idx[:-1, :], np.roll(idx[:-1, :], -1, axis=1)
    c, d = idx[1:, :], np.roll(idx[1:, :], -1, axis=1)
    F = np.concatenate([np.stack([a, d, b], -1).reshape(-1, 3), np.stack([a, c, d], -1).reshape(-1, 3)])
    return P, uv, F


def write_ply(path, V, uv, F):
    with open(path, "wb") as f:
        f.write(("ply\nformat binary_little_endian 1.0\n"
                 f"element vertex {len(V)}\nproperty float x\nproperty float y\nproperty float z\n"
                 "property float u\nproperty float v\n"
                 f"element face {len(F)}\nproperty list uchar int vertex_indices\nend_header\n").encode())
        f.write(np.hstack([V, uv]).astype("<f4").tobytes())
        rec = np.zeros(len(F), dtype=[("n", "u1"), ("i", "<i4", (3,))])
        rec["n"] = 3; rec["i"] = F
        f.write(rec.tobytes())


def sample_surface(V, F, uv, tex, n, rng):
    """Area-weighted surface samples with texture colour (stand-in for an SfM sparse point cloud)."""
    tri = V[F]; area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), axis=1)
    k = rng.choice(len(F), n, p=area / area.sum())
    r1, r2 = rng.random(n), rng.random(n)
    s = np.sqrt(r1); w = np.stack([1 - s, s * (1 - r2), s * r2], -1)
    P = (V[F[k]] * w[..., None]).sum(1)
    UV = (uv[F[k]] * w[..., None]).sum(1) % 1.0
    H, W, _ = tex.shape
    col = tex[(UV[:, 1] * (H - 1)).astype(int), (UV[:, 0] * (W - 1)).astype(int)]
    return P, col


# ----------------------------------------------------------------------------- cameras
def look_at(origin, target, up=(0, 0, 1)):
    """Mitsuba camera-to-world: columns = left, up, forward, origin (Mitsuba camera looks along +Z)."""
    o, t, u = np.array(origin, float), np.array(target, float), np.array(up, float)
    fwd = t - o; fwd /= np.linalg.norm(fwd)
    left = np.cross(u, fwd); left /= np.linalg.norm(left)
    nup = np.cross(fwd, left)
    M = np.eye(4); M[:3, 0], M[:3, 1], M[:3, 2], M[:3, 3] = left, nup, fwd, o
    return M


def mitsuba_to_opencv_w2c(c2w_mi):
    c2w_cv = c2w_mi @ np.diag([-1.0, -1.0, 1.0, 1.0])        # left->right, up->down
    return np.linalg.inv(c2w_cv)


def intrinsics(W, H, fov_x_deg):
    fx = (W / 2) / math.tan(math.radians(fov_x_deg) / 2)
    return np.array([[fx, 0, W / 2], [0, fx, H / 2], [0, 0, 1]], float)


def orbit_trajectory(n_frames, center, r_min, r_max, z_min, z_max, laps=2.0, seed=0):
    """Orbit the chimney while the radius and height oscillate: the same surfaces are seen at
    clearly different distances (what makes water attenuation identifiable)."""
    rng = np.random.default_rng(seed)
    t = np.linspace(0, 1, n_frames)
    ang = 2 * np.pi * laps * t
    r = r_min + (r_max - r_min) * 0.5 * (1 - np.cos(2 * np.pi * 3 * t))
    z = z_min + (z_max - z_min) * 0.5 * (1 - np.cos(2 * np.pi * 2 * t + 1.0))
    cams = []
    for k in range(n_frames):
        o = [center[0] + r[k] * np.cos(ang[k]), center[1] + r[k] * np.sin(ang[k]), z[k]]
        tgt = [center[0] + rng.normal(0, 0.3), center[1] + rng.normal(0, 0.3), center[2] + rng.uniform(0.5, 3.0)]
        cams.append(look_at(o, tgt))
    return cams


def lamp_world(c2w_mi, offset_cv, axis_cv):
    """Lamp pose from an offset/axis given in the OpenCV camera frame (x right, y down, z forward)."""
    c2w_cv = c2w_mi @ np.diag([-1.0, -1.0, 1.0, 1.0])
    pos = c2w_cv[:3, :3] @ np.asarray(offset_cv, float) + c2w_cv[:3, 3]
    d = c2w_cv[:3, :3] @ (np.asarray(axis_cv, float) / np.linalg.norm(axis_cv))
    up = c2w_cv[:3, :3] @ np.array([0.0, -1.0, 0.0])
    return look_at(pos, pos + d, up)


# ----------------------------------------------------------------------------- scene building + rendering
DEFAULT_SCENE = dict(
    seed=0, n_frames=150, width=960, height=540, fov_x=60.0,
    sigma_t=[0.30, 0.10, 0.07], albedo=[0.40, 0.60, 0.70], hg_g=0.8,      # true water
    lamps=[dict(offset_cv=[0.0, 0.7, 0.0], axis_cv=[0.0, -0.10, 1.0],      # true lamp(s), OpenCV camera frame
                intensity=[400.0, 400.0, 400.0], cutoff_angle=45.0, beam_width=25.0)],
    orbit=dict(r_min=3.0, r_max=11.0, z_min=1.8, z_max=5.0, laps=2.0),
    spp=256, max_depth=6, n_points=120000, point_noise=0.01,
)


def terrain_height(h, size_m, x, y):
    n = h.shape[0]
    fx = (x + size_m / 2) / size_m * (n - 1); fy = (y + size_m / 2) / size_m * (n - 1)
    i, j = int(np.clip(fy, 0, n - 2)), int(np.clip(fx, 0, n - 2)); a, b = fy - i, fx - j
    return (h[i, j] * (1 - a) * (1 - b) + h[i, j + 1] * (1 - a) * b + h[i + 1, j] * a * (1 - b) + h[i + 1, j + 1] * a * b)


def build_scene(scene_dir, cfg):
    """Create meshes, textures, camera path, lamp poses, sparse points and the ground-truth file."""
    os.makedirs(f"{scene_dir}/assets", exist_ok=True); os.makedirs(f"{scene_dir}/images", exist_ok=True)
    rng = np.random.default_rng(cfg["seed"])
    size_m = 30.0
    V, uv, F, h = terrain_mesh(size_m, 160, cfg["seed"], 1.2)
    base = terrain_height(h, size_m, 0.0, 0.0)
    tex_floor = make_texture(f"{scene_dir}/assets/floor.png", cfg["seed"] + 10, "floor")
    tex_rock = make_texture(f"{scene_dir}/assets/rock.png", cfg["seed"] + 20, "rock")
    write_ply(f"{scene_dir}/assets/floor.ply", V, uv, F)
    meshes = [("floor", V, uv, F, tex_floor)]
    Pc, uvc, Fc = column_mesh([0.0, 0.0, base - 0.3], 7.0, 1.4, cfg["seed"] + 30)
    write_ply(f"{scene_dir}/assets/chimney.ply", Pc, uvc, Fc); meshes.append(("chimney", Pc, uvc, Fc, tex_rock))
    for k in range(6):
        a = rng.uniform(0, 2 * np.pi); rr = rng.uniform(4.0, 10.0)
        x, y = rr * np.cos(a), rr * np.sin(a)
        Pr, uvr, Fr = rock_mesh([x, y, terrain_height(h, size_m, x, y)], rng.uniform(0.5, 1.0), cfg["seed"] + 40 + k)
        write_ply(f"{scene_dir}/assets/rock{k}.ply", Pr, uvr, Fr); meshes.append((f"rock{k}", Pr, uvr, Fr, tex_rock))

    o = cfg["orbit"]
    cams = orbit_trajectory(cfg["n_frames"], [0.0, 0.0, base], o["r_min"], o["r_max"], o["z_min"], o["z_max"],
                            o["laps"], cfg["seed"])
    for M in cams:                                           # keep the camera above the seafloor
        M[2, 3] = max(M[2, 3], terrain_height(h, size_m, M[0, 3], M[1, 3]) + 1.5)
    W, H = cfg["width"], cfg["height"]; K = intrinsics(W, H, cfg["fov_x"])
    frames = []
    for k, M in enumerate(cams):
        w2c = mitsuba_to_opencv_w2c(M)
        frames.append({"name": f"frame_{k:04d}.png", "R": w2c[:3, :3].tolist(), "t": w2c[:3, 3].tolist(),
                       "c2w_mitsuba": M.tolist()})
    json.dump({"width": W, "height": H, "K": K.tolist(), "source_model": "LampSim", "frames": frames},
              open(f"{scene_dir}/cameras.json", "w"), indent=1)

    # sparse "SfM-like" points with colour (noisy positions)
    allP, allC = [], []
    for name, Vm, uvm, Fm, tex in meshes:
        tri = Vm[Fm]; area = 0.5 * np.linalg.norm(np.cross(tri[:, 1] - tri[:, 0], tri[:, 2] - tri[:, 0]), 1).sum()
        allP.append(area)
    tot = sum(allP); allP, allC = [], []
    for (name, Vm, uvm, Fm, tex), ar in zip(meshes, [0.5 * np.linalg.norm(np.cross(Vm[Fm][:, 1] - Vm[Fm][:, 0], Vm[Fm][:, 2] - Vm[Fm][:, 0]), 1).sum() for _, Vm, _, Fm, _ in meshes]):
        n = max(500, int(cfg["n_points"] * ar / tot))
        P, C = sample_surface(Vm, Fm, uvm, tex, n, rng)
        allP.append(P + rng.normal(0, cfg["point_noise"], P.shape)); allC.append(C)
    P = np.vstack(allP); C = np.vstack(allC)
    np.savez(f"{scene_dir}/points3d.npz", xyz=P.astype(np.float32), rgb=(C * 0.5 * 255).astype(np.uint8))

    gt = dict(cfg)
    gt["note"] = ("sigma_t = true attenuation per metre (compare with beta_D); sigma_s = sigma_t*albedo; "
                  "lamp offsets/axes are in the OpenCV camera frame (x right, y down, z forward), metres")
    gt["sigma_s"] = [float(s * a) for s, a in zip(cfg["sigma_t"], cfg["albedo"])]
    gt["exposure_scale"] = None
    json.dump(gt, open(f"{scene_dir}/gt.json", "w"), indent=1)
    return cams


def _tf(M):
    import mitsuba as mi
    try:
        return mi.ScalarTransform4f(M.tolist())
    except Exception:
        return mi.ScalarTransform4f(mi.ScalarMatrix4f(M.tolist()))


def scene_dict(scene_dir, cfg, c2w_mi, spp, integrator=None):
    water = {"type": "ref", "id": "water"}
    d = {"type": "scene",
         "integrator": integrator or {"type": "volpath", "max_depth": cfg["max_depth"]},
         "water": {"type": "homogeneous", "id": "water",
                   "sigma_t": {"type": "rgb", "value": cfg["sigma_t"]},
                   "albedo": {"type": "rgb", "value": cfg["albedo"]},
                   "phase": {"type": "hg", "g": cfg["hg_g"]}},
         "sensor": {"type": "perspective", "fov": cfg["fov_x"], "fov_axis": "x", "medium": water,
                    "to_world": _tf(c2w_mi),
                    "film": {"type": "hdrfilm", "width": cfg["width"], "height": cfg["height"],
                             "rfilter": {"type": "box"}, "pixel_format": "rgb"},
                    "sampler": {"type": "independent", "sample_count": spp}}}
    for k, L in enumerate(cfg["lamps"]):
        M = lamp_world(c2w_mi, L["offset_cv"], L["axis_cv"])
        d[f"lamp{k}"] = {"type": "spot", "medium": water, "to_world": _tf(M),
                         "intensity": {"type": "rgb", "value": L["intensity"]},
                         "cutoff_angle": L["cutoff_angle"], "beam_width": L["beam_width"]}
    for f in sorted(os.listdir(f"{scene_dir}/assets")):
        if f.endswith(".ply"):
            texf = "floor.png" if f.startswith("floor") else "rock.png"
            d[f[:-4]] = {"type": "ply", "filename": f"{scene_dir}/assets/{f}", "interior": water, "exterior": water,
                         "bsdf": {"type": "twosided", "bsdf": {"type": "diffuse", "reflectance": {
                             "type": "bitmap", "filename": f"{scene_dir}/assets/{texf}"}}}}
    return d


def render_frame(scene_dir, cfg, k, spp=None, depth=False):
    import mitsuba as mi
    meta = json.load(open(f"{scene_dir}/cameras.json"))
    M = np.array(meta["frames"][k]["c2w_mitsuba"])
    img = np.array(mi.render(mi.load_dict(scene_dict(scene_dir, cfg, M, spp or cfg["spp"]))))[..., :3]
    if not depth:
        return img
    dep = np.array(mi.render(mi.load_dict(scene_dict(scene_dir, cfg, M, 4,
                   integrator={"type": "aov", "aovs": "dd.y:depth"}))))[..., 0]
    return img, dep


def remove_fireflies(img, k=4.0):
    from scipy.ndimage import median_filter
    lum = img.mean(-1)
    med = median_filter(lum, size=5)
    mask = lum > k * np.maximum(med, 1e-4)
    out = img.copy()
    for c in range(3):
        out[..., c][mask] = median_filter(img[..., c], size=5)[mask]
    return out, float(mask.mean())


def to_srgb8(img_lin, scale):
    x = np.clip(img_lin * scale, 0, 1)
    x = np.where(x <= 0.0031308, 12.92 * x, 1.055 * x ** (1 / 2.4) - 0.055)
    return (x * 255 + 0.5).astype(np.uint8)
