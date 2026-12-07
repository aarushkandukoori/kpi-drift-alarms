#!/bin/bash
# KAC itself on the replayed stream. Run reproduce.sh first (data + stand-in results).
# Needs: pip install -r requirements.txt -r requirements-kac.txt
# Time on a laptop with an Apple GPU (the only setup tested): Chronos-2 residuals about 1.1 s per window
# (9,200 windows, about 3 hours), then KAC training and scoring, about 7 to 12 minutes per seed for the
# full model and under a minute for the residual-only version.
# If the DistilBERT download fails with a xet error, run with HF_HUB_DISABLE_XET=1.
set -e
cd "$(dirname "$0")"
if [ ! -d third_party/kac ]; then
  git clone https://github.com/ChimanSalavati/kac-telecom-anomaly-detection.git third_party/kac
  git -C third_party/kac checkout 8e6ded035f5a718c3d6dda5515c51d6e8eebc868
fi
DEVICE=${DEVICE:-mps}            # mps, cuda or cpu
python src/kac_descriptions.py   # TelecomTS text for every window (streams about 1 GB, saves 15 MB)
for job in $(python src/kac_residuals.py --list | awk '$2=="todo"{print $1}'); do
  python src/kac_residuals.py --job "$job" --device "$DEVICE"
done
python src/kac_train_score.py --kac-repo third_party/kac --device "$DEVICE" --variants V3 V1
python src/kac_stream.py
python src/kac_report.py
