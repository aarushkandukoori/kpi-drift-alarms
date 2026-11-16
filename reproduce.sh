#!/usr/bin/env bash
# One command: download data, build features, run every stream, rebuild tables and figures.
set -euo pipefail
cd "$(dirname "$0")"
python3 -c "import numpy, pandas, scipy, sklearn, matplotlib" 2>/dev/null || {
  echo "Missing packages. Run: pip install -r requirements.txt"; exit 1; }
python3 src/download_data.py --out data/telecomts
python3 src/build_features.py --data data/telecomts --out data/features.npz
python3 src/run_all.py --features data/features.npz --out results
python3 src/make_report.py --results results
python3 src/describe_drift.py --data data/telecomts --out results/kpi_shifts.csv
echo "Done. See results/ (summary_by_phase.csv, fig1_false_alarms_over_time.png, fig2_tradeoff.png)."
