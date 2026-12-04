"""Crash-safe, resumable experiment utilities for Colab + Google Drive (v2).

v2 adds: compact checkpoints (Gaussian positions fp32, other big tensors fp16, optimizer
moments bf16), a safety lock so two tabs cannot run the same experiment, and a heartbeat.
"""
import csv, json, os, random, shutil, socket, time, uuid
from datetime import datetime

import numpy as np
import torch

SESSION_ID = os.environ.setdefault("LAMPGS_SESSION", f"{socket.gethostname()}-{uuid.uuid4().hex[:8]}")
LOCK_TIMEOUT_MIN = 30


def _atomic_write_json(path, obj):
    tmp = path + ".tmp"
    with open(tmp, "w") as f:
        json.dump(obj, f, indent=2, default=str)
        f.flush(); os.fsync(f.fileno())
    os.replace(tmp, path)


def get_rng_state():
    state = {"python": random.getstate(), "numpy": np.random.get_state(), "torch": torch.get_rng_state()}
    if torch.cuda.is_available():
        state["cuda"] = torch.cuda.get_rng_state_all()
    return state


def set_rng_state(state):
    random.setstate(state["python"]); np.random.set_state(state["numpy"])
    torch.set_rng_state(state["torch"].cpu())
    if "cuda" in state and torch.cuda.is_available():
        torch.cuda.set_rng_state_all([s.cpu() for s in state["cuda"]])


def seed_everything(seed):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _compact(obj, path=""):
    """Shrink big float tensors for checkpoints. Positions ('means') stay fp32, optimizer moments bf16."""
    if isinstance(obj, torch.Tensor):
        if obj.is_floating_point() and obj.numel() > 1000:
            if "optim" in path or "opt" in path:
                return obj.detach().to(torch.bfloat16).cpu()
            if "means" in path:
                return obj.detach().float().cpu()
            return obj.detach().half().cpu()
        return obj.detach().cpu() if obj.is_floating_point() or obj.dtype != torch.uint8 else obj.cpu()
    if isinstance(obj, dict):
        return {k: _compact(v, f"{path}/{k}") for k, v in obj.items()}
    if isinstance(obj, list):
        return [_compact(v, f"{path}/{i}") for i, v in enumerate(obj)]
    if isinstance(obj, tuple):
        return tuple(_compact(v, f"{path}/{i}") for i, v in enumerate(obj))
    return obj


def _to_device(obj, device):
    if isinstance(obj, torch.Tensor):
        return obj.to(device)
    if isinstance(obj, dict):
        return {k: (v if k == "rng" else _to_device(v, device)) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_to_device(v, device) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_to_device(v, device) for v in obj)
    return obj


def _expand(obj):
    if isinstance(obj, torch.Tensor):
        return obj.float() if obj.dtype in (torch.float16, torch.bfloat16) else obj
    if isinstance(obj, dict):
        return {k: _expand(v) for k, v in obj.items()}
    if isinstance(obj, list):
        return [_expand(v) for v in obj]
    if isinstance(obj, tuple):
        return tuple(_expand(v) for v in obj)
    return obj


class Run:
    """One experiment run that can be stopped and resumed at any time (with a cross-tab lock)."""

    def __init__(self, runs_dir, name, config, every_iters=500, every_minutes=10.0, keep_last=1,
                 force_unlock=False):
        self.dir = os.path.join(runs_dir, name)
        self.ckpt_dir = os.path.join(self.dir, "checkpoints")
        os.makedirs(self.ckpt_dir, exist_ok=True)
        self.name, self.config = name, config
        self.every_iters, self.every_seconds, self.keep_last = every_iters, every_minutes * 60, keep_last
        self._last_save_time = time.time()
        self._last_beat = 0.0
        self._metrics_path = os.path.join(self.dir, "metrics.csv")
        self._lock_path = os.path.join(self.dir, "LOCK.json")
        if not self.is_done():
            self._check_config()
            self._acquire_lock(force_unlock)

    # ---- safety lock (one tab per experiment)
    def _acquire_lock(self, force):
        force = force or os.environ.get("LAMPGS_FORCE_UNLOCK") == "1"
        if os.path.exists(self._lock_path) and not force:
            try:
                lk = json.load(open(self._lock_path))
                age = (time.time() - lk.get("heartbeat", 0)) / 60
                if lk.get("session") != SESSION_ID and age < LOCK_TIMEOUT_MIN:
                    raise RuntimeError(
                        f"Experiment '{self.name}' seems to be running in another tab "
                        f"(last heartbeat {age:.0f} min ago). Use another experiment, or wait "
                        f"{LOCK_TIMEOUT_MIN - age:.0f} min if that tab has stopped.")
            except (json.JSONDecodeError, OSError):
                pass
        self._heartbeat(force=True)

    def _heartbeat(self, force=False):
        if force or time.time() - self._last_beat > 300:
            _atomic_write_json(self._lock_path, {"session": SESSION_ID, "heartbeat": time.time(),
                                                 "time": datetime.now().isoformat()})
            self._last_beat = time.time()

    def _release_lock(self):
        if os.path.exists(self._lock_path):
            os.remove(self._lock_path)

    # ---- config safety
    def _check_config(self):
        path = os.path.join(self.dir, "config.json")
        if os.path.exists(path):
            old = json.load(open(path))
            if json.loads(json.dumps(self.config, default=str)) != old:
                raise ValueError(f"Run '{self.name}' already exists with a different config.\n"
                                 f"Use a new run name, or delete {self.dir} to start over.")
        else:
            _atomic_write_json(path, self.config)

    def is_done(self):
        return os.path.exists(os.path.join(self.dir, "DONE.json"))

    def done_info(self):
        return json.load(open(os.path.join(self.dir, "DONE.json")))

    # ---- checkpoints (compact)
    def save(self, iteration, state):
        state = dict(_compact(state), iteration=iteration, rng=get_rng_state(), saved_at=datetime.now().isoformat())
        final = os.path.join(self.ckpt_dir, f"ckpt_{iteration:07d}.pt")
        tmp = final + ".tmp"
        torch.save(state, tmp)
        os.replace(tmp, final)
        _atomic_write_json(os.path.join(self.dir, "latest.json"),
                           {"iteration": iteration, "file": os.path.basename(final)})
        self._last_save_time = time.time()
        self._cleanup()
        self._heartbeat(force=True)
        return final

    def maybe_save(self, iteration, make_state, force=False):
        self._heartbeat()
        due = (iteration + 1) % self.every_iters == 0 or (time.time() - self._last_save_time) > self.every_seconds
        if force or due:
            return self.save(iteration, make_state())
        return None

    def _checkpoints(self):
        return sorted(f for f in os.listdir(self.ckpt_dir) if f.endswith(".pt"))

    def _cleanup(self):
        files = self._checkpoints()
        for f in files[:-self.keep_last]:
            os.remove(os.path.join(self.ckpt_dir, f))
        for f in os.listdir(self.ckpt_dir):
            if f.endswith(".tmp"):
                os.remove(os.path.join(self.ckpt_dir, f))

    def load(self, map_location="cpu"):
        for f in reversed(self._checkpoints()):
            try:
                state = torch.load(os.path.join(self.ckpt_dir, f), map_location="cpu", weights_only=False)
            except Exception as e:
                print(f"[resume] could not read {f} ({e}); trying an older checkpoint")
                continue
            set_rng_state(state["rng"])
            self._trim_metrics(state["iteration"])
            print(f"[resume] '{self.name}': continuing after iteration {state['iteration']} ({f})")
            state = _expand(state)
            if map_location not in (None, "cpu") and "strategy" in state:
                state["strategy"] = _to_device(state["strategy"], map_location)   # optimizers move themselves
            return state
        print(f"[resume] '{self.name}': no checkpoint found, starting from iteration 0")
        self._trim_metrics(-1)
        return None

    # ---- metrics
    def log(self, iteration, values, every=50):
        if iteration % every:
            return
        row = {"iteration": iteration, "time": round(time.time(), 1), **values}
        new = not os.path.exists(self._metrics_path)
        with open(self._metrics_path, "a", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(row.keys()))
            if new:
                w.writeheader()
            w.writerow({k: (float(v) if hasattr(v, "item") else v) for k, v in row.items()})

    def _trim_metrics(self, last_iteration):
        if not os.path.exists(self._metrics_path):
            return
        rows = list(csv.DictReader(open(self._metrics_path)))
        if not rows:
            return
        keep = [r for r in rows if int(r["iteration"]) <= last_iteration]
        tmp = self._metrics_path + ".tmp"
        with open(tmp, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            w.writeheader(); w.writerows(keep)
        os.replace(tmp, self._metrics_path)

    # ---- finishing: small result file FIRST, then cleanup
    def finish(self, results, keep_final_checkpoint=False):
        _atomic_write_json(os.path.join(self.dir, "DONE.json"),
                           {"finished_at": datetime.now().isoformat(), "results": results})
        if not keep_final_checkpoint:
            shutil.rmtree(self.ckpt_dir, ignore_errors=True)
        self._release_lock()
        print(f"[resume] '{self.name}' finished: {results}")


def copy_to_local(drive_path, local_path):
    marker = os.path.join(local_path, ".copied")
    if os.path.exists(marker):
        return local_path
    if os.path.exists(local_path):
        shutil.rmtree(local_path)
    shutil.copytree(drive_path, local_path)
    open(marker, "w").close()
    return local_path


def sync_drive(drive_module, mount_point="/content/drive", timeout_min=10):
    """Wait (at most timeout_min) for Colab's background upload, then remount."""
    try:
        drive_module.flush_and_unmount(timeout_ms=int(timeout_min * 60 * 1000))
        print("Drive upload finished.")
    except Exception as e:
        print(f"Drive upload still in progress after {timeout_min} min ({type(e).__name__}); "
              f"it continues in the background while this session is open.")
    drive_module.mount(mount_point, force_remount=True)
