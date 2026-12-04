# LampGS: Gaussian Splatting with a Physically Parameterized Co-Moving Lamp and Shared Water Attenuation

Code and result files for the paper *LampGS: Gaussian Splatting with a Physically Parameterized
Co-Moving Lamp and Shared Water Attenuation for Underwater Scene Reconstruction* (under review).

## Contents
- `code/lampgs/` - all training and data code
  - `train_lamp.py`: LampGS (co-moving lamp, shared attenuation, lamp-driven backscatter) and the RIF-style baseline (`light_model="rif"`)
  - `train_3dgs.py`: 3D Gaussian Splatting baseline; `train_water.py`: sunlight water-model baseline
  - `data.py`, `colmap_io.py`, `losses.py` (PSNR, SSIM), `resume.py`, `tabrun.py` (resumable Colab runner)
  - `lampsim.py`: generator of the LampSim benchmark (Mitsuba 3 path tracing)
  - `prepare_seathru.py`, `prepare_bnu.py`, `export_colmap.py`: data preparation and export for external baselines
- `colab/reproduce_run.py` - one Colab cell that re-runs any run of the paper from its `runs/<run name>/config.json`
- `watersplatting/` - how WaterSplatting (nerfstudio 1.1.4) was installed, run and evaluated with our metric code
- `runs/<run name>/` - for every run: `config.json` (exact settings), `DONE.json` (final test metrics and learned
  lamp/water parameters), `eval_curve.csv`, `test_per_image.json`
- `results/` - result tables (CSV/JSON); `results/watersplatting/` - our metrics for the 36 WaterSplatting runs

## Data (NOT included)
- LampSim: regenerate with `code/lampgs/lampsim.py`.
- BNU, Eiffel Tower and SeaThru-NeRF: obtain them from their original authors; they are not redistributed here.

## How to reproduce a result
Every number in the paper comes from one run folder in `runs/` (for example `lampgs_physics_LampSim_S2_30k`,
`..._s1_30k` and `..._s2_30k` are seeds 0, 1 and 2). Its `config.json` holds every setting; `colab/reproduce_run.py`
re-runs it on a Colab T4 GPU (about 30 minutes per run). Run folders whose names start with `quicktest`, `diag` or
`resume_test` are development runs that are not reported in the paper.

## Requirements
Python 3 with a CUDA GPU (we used Google Colab, NVIDIA T4): PyTorch with CUDA, gsplat, numpy, Pillow, imageio,
opencv-python-headless, plyfile, lpips; Mitsuba 3 for `lampsim.py`. See `requirements.txt`.

## How to cite
The citation will be added when the paper is published.

## Licence
Code: MIT (see `LICENSE`).
