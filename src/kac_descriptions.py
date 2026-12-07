"""Text summaries for KAC's text branch: the TelecomTS description of each window.

On TelecomTS, KAC's text input is the description that ships with each
TelecomTS chunk (masked with KAC's word list before it is tokenized).
TelecomTS chunks are 128-step windows taken every 32 steps, so every window of
the replay (non-overlapping, starting at rows 0, 128, 256, ...) is exactly one
TelecomTS chunk. This script streams the normal chunk files from Hugging Face
(about 1 GB, read line by line, nothing big is saved), finds the chunk that
starts at each window's first row, checks that its 16 KPI series equal the
window, and keeps its description. TelecomTS skipped some chunks in the long
recordings (about 1 in 30 windows has no chunk starting at its first row); those
windows get the description of the nearest chunk (start 32 or 64 steps away, so
the two windows share at least half their steps). Anomaly windows already are
chunks, so their own descriptions are used.

Output: data/kac/descriptions.json, a map from window key to text (same keys
as src/kac_residuals.py).

Usage: python src/kac_descriptions.py [--data data/telecomts] [--out data/kac]
"""
import argparse
import io
import json
import os
import urllib.request

import numpy as np
import pandas as pd

from kpidrift import APPS, KPIS, NORMAL_FILES, T, load_normal_windows

BASE = "https://huggingface.co/datasets/AliMaatouk/TelecomTS/resolve/main/"


def stream_lines(url):
    with urllib.request.urlopen(url) as r:
        for line in io.TextIOWrapper(r, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def anomaly_descriptions(data_dir):
    """Same order as kpidrift.load_anomaly_windows."""
    import glob
    out = []
    for path in sorted(glob.glob(os.path.join(data_dir, "anomalous/**/chunked.jsonl"), recursive=True)):
        for line in open(path):
            ch = json.loads(line)
            if not ch["anomalies"].get("exists"):
                continue
            X = np.array([ch["KPIs"][k] for k in KPIS], dtype=np.float64).T
            if X.shape != (T, len(KPIS)):
                continue
            out.append(ch["description"])
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="data/kac")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    N = load_normal_windows(args.data)
    keys, text, source, counts = [], [], {}, {"exact": 0, "nearest": 0}
    for regime, pattern in NORMAL_FILES.items():
        for app in APPS:
            raw = pattern.format(app=app)
            ts = pd.read_csv(os.path.join(args.data, raw), usecols=["timestamp"])["timestamp"]
            row_of = {t: i for i, t in enumerate(ts)}
            n_win = len(N[(regime, app)])
            by_start = {}
            url = BASE + raw.replace("/raw/metrics.csv", "/processed/chunked.jsonl")
            for ch in stream_lines(url):
                i = row_of.get(ch["start_time"])
                if i is None:
                    continue
                by_start[i] = ch["description"]
                if i % T == 0 and i // T < n_win:
                    X = np.array([ch["KPIs"][k] for k in KPIS], dtype=np.float64).T
                    if not np.allclose(X, N[(regime, app)][i // T], equal_nan=True):
                        raise SystemExit(f"KPI mismatch in {raw} window {i // T}")
            n_exact, n_near = 0, 0
            for w in range(n_win):
                start = w * T
                if start in by_start:
                    d, n_exact = by_start[start], n_exact + 1
                else:
                    near = [start + o for o in (-32, 32, -64, 64) if start + o in by_start]
                    if not near:
                        raise SystemExit(f"no chunk near {raw} window {w}")
                    d, n_near = by_start[near[0]], n_near + 1
                keys.append(f"normal|{regime}|{app}|{w}")
                text.append(d)
                source[f"normal|{regime}|{app}|{w}"] = "exact" if start in by_start else "nearest"
            counts["exact"] += n_exact; counts["nearest"] += n_near
            print(f"{regime:7s} {app:8s} windows {n_win:4d}  exact chunk {n_exact:4d}  nearest chunk {n_near}", flush=True)
    for i, d in enumerate(anomaly_descriptions(args.data)):
        keys.append(f"anom|{i}")
        text.append(d)
    with open(os.path.join(args.out, "descriptions.json"), "w") as f:
        json.dump(dict(zip(keys, text)), f)
    with open(os.path.join(args.out, "description_source.json"), "w") as f:
        json.dump({"counts": counts, "source": source}, f)
    print(f"saved {len(keys)} descriptions; normal windows: {counts['exact']} exact chunk, "
          f"{counts['nearest']} nearest chunk; {sum(1 for t in text if not t)} empty")


if __name__ == "__main__":
    main()
