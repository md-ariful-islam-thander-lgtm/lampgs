# Installing WaterSplatting (used as an external baseline)

Run on an AutoDL RTX 4080 SUPER instance (CUDA arch 8.9). Commands as used for the paper:

```bash
# 1) base install (install_ws.sh) - nerfstudio + water-splatting repo
export TORCH_CUDA_ARCH_LIST="8.9"; export MAX_JOBS=10
echo "torch==2.1.2" > /root/autodl-tmp/pin.txt; echo "torchvision==0.16.2" >> /root/autodl-tmp/pin.txt
pip install ninja -c pin.txt
pip install nerfstudio==1.1.4 -c pin.txt
source /etc/network_turbo            # AutoDL proxy, needed for GitHub
git clone --recursive https://github.com/water-splatting/water-splatting.git
unset http_proxy https_proxy
# 2) FIX: newest pip has no --no-use-pep517 -> downgrade pip first (fix_ws.sh)
python -m pip install "pip==24.0"
cd water-splatting && pip install --no-use-pep517 -e . -c /root/autodl-tmp/pin.txt
# 3) FIX: tiny-cuda-nn is REQUIRED (without it: "optimizer got an empty parameter list") (fix_tcnn.sh)
export TCNN_CUDA_ARCHITECTURES=89; source /etc/network_turbo
git clone --recursive https://github.com/NVlabs/tiny-cuda-nn.git; unset http_proxy https_proxy
cd tiny-cuda-nn/bindings/torch && pip install --no-build-isolation . -c /root/autodl-tmp/pin.txt
# 4) lpips for our own metrics
pip install lpips
# verify (the method must appear in this list; exit code alone is NOT a valid check)
ns-train --help 2>&1 | grep -o "water-splatting[a-z-]*" | sort -u
```

Then put `our_eval.py` and `run_queue.sh` in `/root/autodl-tmp`, place the scenes exported with `code/lampgs/export_colmap.py` there, and run `nohup bash run_queue.sh > queue.log 2>&1 &`. `our_eval.py` computes PSNR/SSIM with exactly the code of `code/lampgs/losses.py`, LPIPS (AlexNet) and depth errors on LampSim.
