# ===== Reproduce any run of the paper in Google Colab (GPU T4) =====
# 1) Put this repository's code folder on Drive as  MyDrive/LampGS/code/lampgs/
# 2) Prepare the data on Drive as  MyDrive/LampGS/data/processed/<dataset>/<scene>/
#    (LampSim: code/lampgs/lampsim.py; SeaThru-NeRF: prepare_seathru.py; BNU: prepare_bnu.py; Eiffel Tower: data.py)
# 3) Copy runs/<RUN>/config.json of this repository to  MyDrive/LampGS/configs/<RUN>.json
# 4) Set RUN below and run this cell. Results are written to MyDrive/LampGS/runs/<RUN>/ (resumable).
RUN = 'lampgs_physics_LampSim_S2_30k'
import sys
assert 'gsplat' not in sys.modules, 'Runtime -> Restart session first, then run this cell again'
from google.colab import drive
drive.mount('/content/drive', force_remount=True)
import os, json, shutil
PROJECT = '/content/drive/MyDrive/LampGS'
os.environ['TORCH_EXTENSIONS_DIR'] = '/content/torch_ext'; os.makedirs('/content/torch_ext', exist_ok=True)
sys.path.insert(0, f'{PROJECT}/code')
!pip install -q gsplat ninja plyfile imageio opencv-python-headless lpips
cfg = json.load(open(f'{PROJECT}/configs/{RUN}.json'))
scene = cfg['scene']
cfg['dataset'] = ('LampSim' if scene.startswith('S') else 'BNU' if scene.startswith(('tank', 'erie'))
                  else 'EiffelTower' if scene.startswith('Eiffel') else 'SeaThruNeRF')
kind = cfg.pop('method')                                        # 'lampgs', '3dgs' or 'water'
if cfg.get('n_freq', 4) != 4:                                  # RIF-style sensitivity runs with 8 Fourier frequencies:
    import lampgs.train_lamp as TL, lampgs.resume as R          # run_tab reloads the module, so train directly
    from lampgs.tabrun import local_copy, verify
    TL.LightField.__init__.__defaults__ = (64, cfg['n_freq'])
    data = local_copy(f"{PROJECT}/data/processed/{cfg.pop('dataset')}", scene)
    TL.train(cfg, data, f'{PROJECT}/runs', run_name=RUN); R.sync_drive(drive, timeout_min=10); verify(PROJECT, RUN)
else:
    from lampgs.tabrun import run_tab
    run_tab(kind, RUN, cfg)
