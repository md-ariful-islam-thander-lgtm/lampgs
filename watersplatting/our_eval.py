import sys, json, re, torch, numpy as np, torch.nn.functional as F
from pathlib import Path
from PIL import Image
from nerfstudio.utils.eval_utils import eval_setup
import lpips
def _win(size=11, sigma=1.5, c=3, dev='cpu'):
    x = torch.arange(size, dtype=torch.float32, device=dev) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].repeat(c, 1, 1, 1)
def ssim(a, b, ws=11):   # identical to lampgs/losses.py
    c = a.shape[1]; w = _win(ws, 1.5, c, a.device); pad = ws // 2
    m1 = F.conv2d(a, w, padding=pad, groups=c); m2 = F.conv2d(b, w, padding=pad, groups=c)
    s1 = F.conv2d(a * a, w, padding=pad, groups=c) - m1 ** 2; s2 = F.conv2d(b * b, w, padding=pad, groups=c) - m2 ** 2
    s12 = F.conv2d(a * b, w, padding=pad, groups=c) - m1 * m2; C1, C2 = 0.01 ** 2, 0.03 ** 2
    return (((2 * m1 * m2 + C1) * (2 * s12 + C2)) / ((m1 ** 2 + m2 ** 2 + C1) * (s1 + s2 + C2))).mean()
def psnr(a, b):          # identical to lampgs/losses.py
    return -10 * torch.log10(((a - b) ** 2).mean().clamp_min(1e-10))
cfg, scene_dir, out_json = sys.argv[1:4]; gtd = sys.argv[4] if len(sys.argv) > 4 else None
config, pipeline, _, step = eval_setup(Path(cfg), test_mode='test')
scale = json.load(open(Path(cfg).parent / 'dataparser_transforms.json'))['scale']
ds = pipeline.datamanager.eval_dataset
lp = lpips.LPIPS(net='alex', verbose=False).cuda()
rows = []
for i in range(len(ds)):
    name = Path(ds.image_filenames[i]).name
    cam = ds.cameras[i:i + 1].to('cuda')
    with torch.no_grad():
        out = pipeline.model.get_outputs_for_camera(cam)
        pred = out['rgb'].clamp(0, 1).float()
        gt = torch.from_numpy(np.asarray(Image.open(Path(scene_dir) / 'images' / name).convert('RGB'), dtype=np.float32) / 255.).cuda()
        assert pred.shape == gt.shape, (pred.shape, gt.shape)
        p, g = pred.permute(2, 0, 1)[None], gt.permute(2, 0, 1)[None]
        r = {'name': name, 'psnr': psnr(p, g).item(), 'ssim': ssim(p, g).item(), 'lpips': lp(p * 2 - 1, g * 2 - 1).item()}
        if gtd:
            stem = re.sub(r'^\d{5}_', '', Path(name).stem)
            D = torch.from_numpy(np.load(Path(gtd) / f'{stem}.npy').astype(np.float32)).cuda()
            H, W = D.shape
            z = out['depth'][..., 0].float() / scale
            assert z.shape == D.shape, (z.shape, D.shape)
            fx, fy, cx, cy = [float(getattr(cam, k)) for k in ('fx', 'fy', 'cx', 'cy')]
            v, u = torch.meshgrid(torch.arange(H, device='cuda') + 0.5, torch.arange(W, device='cuda') + 0.5, indexing='ij')
            ray = torch.sqrt(((u - cx) / fx) ** 2 + ((v - cy) / fy) ** 2 + 1)
            m = (D > 0.05) & (out['accumulation'][..., 0] > 0.5)
            for tag, pr in (('', z * ray), ('_zonly', z)):
                pp, gg = pr[m], D[m]
                r['absrel' + tag] = ((pp - gg).abs() / gg).mean().item()
                r['median_ratio' + tag] = (pp / gg).median().item()
                if tag == '':
                    r['rmse'] = ((pp - gg) ** 2).mean().sqrt().item()
                    r['delta125'] = (torch.maximum(pp / gg, gg / pp) < 1.25).float().mean().item()
            r['coverage'] = m.float().sum().item() / max(1.0, (D > 0.05).float().sum().item())
    rows.append(r)
mean = {k: float(np.mean([r[k] for r in rows])) for k in rows[0] if k != 'name'}
json.dump({'step': step, 'n_test': len(rows), 'mean': mean, 'rows': rows}, open(out_json, 'w'), indent=1)
print('OURS', Path(out_json).stem, ' '.join(f'{k} {v:.4f}' for k, v in mean.items()), '| n_test', len(rows))
