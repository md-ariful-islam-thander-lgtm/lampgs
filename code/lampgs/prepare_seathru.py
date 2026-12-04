"""Undistort SeaThru-NeRF scenes (OPENCV camera model) into pinhole images + a simple JSON."""
import os, json
import numpy as np
import cv2
from lampgs.colmap_io import load_colmap, find_sparse_dir, qvec_to_rotmat, intrinsics_matrix


def prepare_scene(scene_dir, out_dir, image_folder=None):
    done_flag = os.path.join(out_dir, ".prepared")
    if os.path.exists(done_flag):
        print("  already prepared:", out_dir)
        return out_dir
    cams, imgs, pts = load_colmap(find_sparse_dir(scene_dir))
    if image_folder is None:
        image_folder = [d for d in os.listdir(scene_dir) if d.lower() == "images_wb"][0]
    os.makedirs(os.path.join(out_dir, "images"), exist_ok=True)
    assert len(cams) == 1, "expected one shared camera"
    cam = list(cams.values())[0]
    w, h = int(cam["width"]), int(cam["height"])
    K = intrinsics_matrix(cam)
    p = cam["params"]
    dist = np.zeros(5)
    if cam["model"] == "OPENCV":
        dist[:4] = p[4:8]
    elif cam["model"] in ("SIMPLE_RADIAL", "RADIAL"):
        dist[0] = p[3]
        if cam["model"] == "RADIAL":
            dist[1] = p[4]
    newK, roi = cv2.getOptimalNewCameraMatrix(K, dist, (w, h), 0, (w, h))
    x0, y0, rw, rh = roi
    finalK = newK.copy(); finalK[0, 2] -= x0; finalK[1, 2] -= y0
    frames = []
    for iid in sorted(imgs, key=lambda i: imgs[i]["name"]):
        im = imgs[iid]
        img = cv2.imread(os.path.join(scene_dir, image_folder, im["name"]), cv2.IMREAD_UNCHANGED)
        und = cv2.undistort(img, K, dist, None, newK)[y0:y0 + rh, x0:x0 + rw]
        name = os.path.splitext(im["name"])[0] + ".png"
        cv2.imwrite(os.path.join(out_dir, "images", name), und)
        frames.append({"name": name, "R": qvec_to_rotmat(im["qvec"]).tolist(), "t": im["tvec"].tolist()})
    with open(os.path.join(out_dir, "cameras.json"), "w") as f:
        json.dump({"width": int(rw), "height": int(rh), "K": finalK.tolist(),
                   "source_model": cam["model"], "frames": frames}, f, indent=1)
    np.savez(os.path.join(out_dir, "points3d.npz"), xyz=pts["xyz"], rgb=pts["rgb"])
    open(done_flag, "w").close()
    print(f"  {len(frames)} images, undistorted size {rw}x{rh}, {len(pts['xyz'])} points")
    return out_dir
