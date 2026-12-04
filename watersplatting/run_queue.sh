#!/bin/bash
cd /root/autodl-tmp
SCENES="LampSim/S2 LampSim/S1 BNU/tank_low BNU/tank_mid BNU/tank_high BNU/erie01 BNU/erie02 EiffelTower/Eiffel2020_W2 SeaThruNeRF/IUI3-RedSea SeaThruNeRF/Curasao SeaThruNeRF/JapaneseGradens-RedSea SeaThruNeRF/Panama"
mkdir -p ws_runs ws_results ws_ours
for SEED in 0 1 2; do
  for S in $SCENES; do
    NAME=$(basename $S)_s$SEED
    if [ -f ws_ours/$NAME.json ]; then echo "SKIP $NAME (done)"; continue; fi
    CFG=ws_runs/$NAME/water-splatting/run/config.yml
    T0=$(date +%s)
    if [ -f ws_results/$NAME.json ] && [ -d ws_runs/$NAME/water-splatting/run/nerfstudio_models ]; then
      echo "EVAL_ONLY $NAME  $(date '+%m-%d %H:%M')"
    else
      rm -rf ws_runs/$NAME ws_results/$NAME.json; echo "START $NAME  $(date '+%m-%d %H:%M')"
      ns-train water-splatting --output-dir ws_runs --experiment-name $NAME --timestamp run --machine.seed $SEED \
        --vis tensorboard --viewer.quit-on-train-completion True \
        --steps-per-eval-all-images 1000000 --steps-per-eval-image 1000000 \
        colmap --data $S --colmap-path sparse/0 --images-path images --downscale-factor 1 \
        --eval-mode interval --eval-interval 8 > ws_runs/$NAME.train.log 2>&1
      if [ ! -f "$CFG" ]; then echo "FAILED_TRAIN $NAME (see ws_runs/$NAME.train.log)"; continue; fi
      RO=""; [ "$SEED" = "0" ] && RO="--render-output-path ws_runs/$NAME/renders"
      ns-eval --load-config $CFG --output-path ws_results/$NAME.json $RO > ws_runs/$NAME.eval.log 2>&1
      if [ ! -f ws_results/$NAME.json ]; then echo "FAILED_EVAL $NAME (see ws_runs/$NAME.eval.log)"; continue; fi
    fi
    GTD=""; case $S in LampSim/*) GTD="gtdepth/processed/LampSim/$(basename $S)/depth";; esac
    python our_eval.py $CFG $S ws_ours/$NAME.json $GTD > ws_runs/$NAME.ours.log 2>&1
    M=$(( ($(date +%s) - T0) / 60 ))
    if [ -f ws_ours/$NAME.json ]; then
      echo "RESULT $(grep OURS ws_runs/$NAME.ours.log | cut -c6-) | $M min"
      [ "$SEED" != "0" ] && rm -rf ws_runs/$NAME/water-splatting/run/nerfstudio_models
    else
      echo "FAILED_OURS $NAME (see ws_runs/$NAME.ours.log)"
    fi
    zip -qr ws_results.zip ws_results ws_ours ws_runs/*.log ws_runs/*/water-splatting/run/config.yml ws_runs/*/water-splatting/run/dataparser_transforms.json ws_runs/*/renders 2>/dev/null
  done
done
echo "QUEUE_FINISHED  $(date '+%m-%d %H:%M')"
