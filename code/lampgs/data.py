"""Loads a prepared scene into GPU tensors."""
import os, json
import numpy as np
import torch
from PIL import Image


class Scene:
    def __init__(self, scene_dir, max_width=1400, test_every=8, device="cuda"):
        with open(os.path.join(scene_dir, "cameras.json")) as f:
            meta = json.load(f)
        W, H = meta["width"], meta["height"]
        s = min(1.0, max_width / W)
        self.width, self.height = int(round(W * s)), int(round(H * s))
        K = np.array(meta["K"], dtype=np.float32)
        K[0] *= self.width / W; K[1] *= self.height / H
        self.K = torch.tensor(K, device=device)

        self.names, viewmats, images = [], [], []
        for fr in meta["frames"]:
            v = np.eye(4, dtype=np.float32)
            v[:3, :3] = np.array(fr["R"]); v[:3, 3] = np.array(fr["t"])
            viewmats.append(v)
            img = Image.open(os.path.join(scene_dir, "images", fr["name"])).convert("RGB")
            if s < 1.0:
                img = img.resize((self.width, self.height), Image.LANCZOS)
            images.append(np.asarray(img, dtype=np.uint8))
            self.names.append(fr["name"])
        self.viewmats = torch.tensor(np.stack(viewmats), device=device)
        self.images = torch.tensor(np.stack(images), device=device)
        idx = np.arange(len(meta["frames"]))
        self.test_idx = idx[idx % test_every == 0].tolist()
        self.train_idx = [i for i in idx.tolist() if i not in self.test_idx]

        pts = np.load(os.path.join(scene_dir, "points3d.npz"))
        self.points = torch.tensor(pts["xyz"], dtype=torch.float32, device=device)
        self.points_rgb = torch.tensor(pts["rgb"], dtype=torch.float32, device=device) / 255.0
        centers = torch.linalg.inv(self.viewmats)[:, :3, 3]
        self.scene_scale = float((centers - centers.mean(0)).norm(dim=1).max() * 1.1)

    def image(self, i):
        return self.images[i].float() / 255.0
