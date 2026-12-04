"""One-call runner for multi-tab experiments: copy data to local disk -> train (resumable) -> upload -> verify."""
import os, json, shutil, importlib

TRAINERS = {"lampgs": "lampgs.train_lamp", "3dgs": "lampgs.train_3dgs", "water": "lampgs.train_water"}


def status(project, run_name):
    d = f"{project}/runs/{run_name}"
    if os.path.exists(f"{d}/DONE.json"):
        return "DONE"
    if os.path.exists(f"{d}/latest.json"):
        return f"in progress after iteration {json.load(open(f'{d}/latest.json'))['iteration']}"
    return "not started"


def verify(project, run_name):
    d = f"{project}/runs/{run_name}"
    ok = os.path.exists(f"{d}/DONE.json")
    print(("  OK       " if ok else "  MISSING  ") + "DONE.json (results)")
    for f in ["eval_curve.csv", "test_per_image.json"]:
        print(("  OK       " if os.path.exists(f"{d}/{f}") else "  pending  ") + f)
    n = len(os.listdir(f"{d}/test_renders")) if os.path.exists(f"{d}/test_renders") else 0
    print(f"  {'OK      ' if n else 'pending '} test_renders: {n} images")
    print("RESULT:", "RESULTS SAVED IN DRIVE: safe to close" if ok else
          "results not in Drive yet: keep the tab open, or tell Claude")
    return ok


def local_copy(drive_data, scene, local_root="/content/local_data"):
    """Copy one prepared scene from Drive to this window's fast local disk (once per session)."""
    src, dst = f"{drive_data}/{scene}", f"{local_root}/{os.path.basename(drive_data)}/{scene}"
    marker = f"{dst}/.copied"
    if not os.path.exists(marker):
        meta = json.load(open(f"{src}/cameras.json"))
        need = [f["name"] for f in meta["frames"]]
        missing = [n for n in need if not os.path.exists(f"{src}/images/{n}")]
        if missing:
            raise FileNotFoundError(f"{len(missing)} images missing in Drive, e.g. {missing[:3]}: tell Claude")
        if os.path.exists(dst):
            shutil.rmtree(dst)
        os.makedirs(f"{dst}/images")
        for f in ["cameras.json", "points3d.npz"]:
            shutil.copy(f"{src}/{f}", f"{dst}/{f}")
        for n in need:
            shutil.copy(f"{src}/images/{n}", f"{dst}/images/{n}")
        open(marker, "w").close()
        print(f"Data copied to local disk: {len(need)} images")
    return os.path.dirname(dst)


def run_tab(kind, run_name, cfg, project="/content/drive/MyDrive/LampGS", sync_minutes=10):
    from google.colab import drive
    import lampgs.resume as R
    importlib.reload(R)
    M = importlib.import_module(TRAINERS[kind]); importlib.reload(M)
    cfg = dict(cfg)
    data = local_copy(f"{project}/data/processed/{cfg.pop('dataset')}", cfg["scene"])
    print(f"Experiment {run_name}: {status(project, run_name)}")
    res = M.train(cfg, data, f"{project}/runs", run_name=run_name)
    print(json.dumps(res, indent=1))
    print(f"\nUploading to Drive (waiting at most {sync_minutes} min)...")
    R.sync_drive(drive, timeout_min=sync_minutes)
    verify(project, run_name)
    return res
