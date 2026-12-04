"""Minimal COLMAP model reader (binary or text). No extra packages needed."""
import os, struct
import numpy as np

CAMERA_MODELS = {0: ("SIMPLE_PINHOLE", 3), 1: ("PINHOLE", 4), 2: ("SIMPLE_RADIAL", 4),
                 3: ("RADIAL", 5), 4: ("OPENCV", 8), 5: ("OPENCV_FISHEYE", 8),
                 6: ("FULL_OPENCV", 12), 7: ("FOV", 5), 8: ("SIMPLE_RADIAL_FISHEYE", 4),
                 9: ("RADIAL_FISHEYE", 5), 10: ("THIN_PRISM_FISHEYE", 12)}


def _read(f, fmt):
    size = struct.calcsize("<" + fmt)
    return struct.unpack("<" + fmt, f.read(size))


def _cameras_bin(path):
    cams = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            cid, mid, w, h = _read(f, "iiQQ")
            name, k = CAMERA_MODELS[mid]
            cams[cid] = dict(model=name, width=w, height=h, params=np.array(_read(f, "d" * k)))
    return cams


def _images_bin(path):
    imgs = {}
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            vals = _read(f, "i" + "d" * 7 + "i")
            iid, q, t, cid = vals[0], np.array(vals[1:5]), np.array(vals[5:8]), vals[8]
            name = b""
            while True:
                c = f.read(1)
                if c == b"\x00":
                    break
                name += c
            (npts,) = _read(f, "Q")
            f.seek(npts * 24, 1)
            imgs[iid] = dict(name=name.decode(), camera_id=cid, qvec=q, tvec=t)
    return imgs


def _points_bin(path):
    xyz, rgb, err = [], [], []
    with open(path, "rb") as f:
        (n,) = _read(f, "Q")
        for _ in range(n):
            vals = _read(f, "Q" + "ddd" + "BBB" + "d")
            xyz.append(vals[1:4]); rgb.append(vals[4:7]); err.append(vals[7])
            (tl,) = _read(f, "Q")
            f.seek(tl * 8, 1)
    return dict(xyz=np.array(xyz, np.float32).reshape(-1, 3),
                rgb=np.array(rgb, np.uint8).reshape(-1, 3), error=np.array(err, np.float32))


def _lines(path):
    with open(path) as f:
        for line in f:
            line = line.strip()
            if line and not line.startswith("#"):
                yield line


def _cameras_txt(path):
    cams = {}
    for line in _lines(path):
        p = line.split()
        cams[int(p[0])] = dict(model=p[1], width=int(p[2]), height=int(p[3]),
                               params=np.array([float(x) for x in p[4:]]))
    return cams


def _images_txt(path):
    imgs = {}
    for line in _lines(path):
        p = line.split()
        if len(p) >= 10 and p[-1].lower().endswith((".png", ".jpg", ".jpeg", ".tif", ".tiff")):
            imgs[int(p[0])] = dict(name=p[9], camera_id=int(p[8]),
                                   qvec=np.array([float(x) for x in p[1:5]]),
                                   tvec=np.array([float(x) for x in p[5:8]]))
    return imgs


def _points_txt(path):
    xyz, rgb, err = [], [], []
    for line in _lines(path):
        p = line.split()
        xyz.append([float(x) for x in p[1:4]]); rgb.append([int(x) for x in p[4:7]]); err.append(float(p[7]))
    return dict(xyz=np.array(xyz, np.float32).reshape(-1, 3),
                rgb=np.array(rgb, np.uint8).reshape(-1, 3), error=np.array(err, np.float32))


def find_sparse_dir(scene_dir):
    for root, _, files in os.walk(scene_dir):
        if "cameras.bin" in files or "cameras.txt" in files:
            return root
    raise FileNotFoundError(f"No COLMAP model (cameras.bin/txt) found under {scene_dir}")


def load_colmap(sparse_dir):
    ext = ".bin" if os.path.exists(os.path.join(sparse_dir, "cameras.bin")) else ".txt"
    j = lambda n: os.path.join(sparse_dir, n + ext)
    if ext == ".bin":
        return _cameras_bin(j("cameras")), _images_bin(j("images")), _points_bin(j("points3D"))
    return _cameras_txt(j("cameras")), _images_txt(j("images")), _points_txt(j("points3D"))


def qvec_to_rotmat(q):
    w, x, y, z = q
    return np.array([[1 - 2 * y * y - 2 * z * z, 2 * x * y - 2 * w * z, 2 * x * z + 2 * w * y],
                     [2 * x * y + 2 * w * z, 1 - 2 * x * x - 2 * z * z, 2 * y * z - 2 * w * x],
                     [2 * x * z - 2 * w * y, 2 * y * z + 2 * w * x, 1 - 2 * x * x - 2 * y * y]])


def intrinsics_matrix(cam):
    m, p = cam["model"], cam["params"]
    if m in ("SIMPLE_PINHOLE", "SIMPLE_RADIAL", "RADIAL", "SIMPLE_RADIAL_FISHEYE", "RADIAL_FISHEYE"):
        fx = fy = p[0]; cx, cy = p[1], p[2]
    else:
        fx, fy, cx, cy = p[0], p[1], p[2], p[3]
    return np.array([[fx, 0, cx], [0, fy, cy], [0, 0, 1]], dtype=np.float64)
