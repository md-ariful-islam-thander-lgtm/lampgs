import torch
import torch.nn.functional as F


def _gaussian_window(size=11, sigma=1.5, channels=3, device="cpu"):
    x = torch.arange(size, dtype=torch.float32, device=device) - size // 2
    g = torch.exp(-x ** 2 / (2 * sigma ** 2)); g = g / g.sum()
    return (g[:, None] @ g[None, :])[None, None].repeat(channels, 1, 1, 1)


def ssim(img1, img2, window_size=11):
    """img: (B,3,H,W) in [0,1]. Returns mean SSIM."""
    c = img1.shape[1]
    w = _gaussian_window(window_size, 1.5, c, img1.device)
    pad = window_size // 2
    mu1 = F.conv2d(img1, w, padding=pad, groups=c); mu2 = F.conv2d(img2, w, padding=pad, groups=c)
    mu1_sq, mu2_sq, mu12 = mu1 ** 2, mu2 ** 2, mu1 * mu2
    s1 = F.conv2d(img1 * img1, w, padding=pad, groups=c) - mu1_sq
    s2 = F.conv2d(img2 * img2, w, padding=pad, groups=c) - mu2_sq
    s12 = F.conv2d(img1 * img2, w, padding=pad, groups=c) - mu12
    C1, C2 = 0.01 ** 2, 0.03 ** 2
    m = ((2 * mu12 + C1) * (2 * s12 + C2)) / ((mu1_sq + mu2_sq + C1) * (s1 + s2 + C2))
    return m.mean()


def psnr(img1, img2):
    mse = ((img1 - img2) ** 2).mean()
    return -10 * torch.log10(mse.clamp_min(1e-10))
