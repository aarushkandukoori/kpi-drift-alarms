"""Cut TelecomTS into windows and compute both feature sets once (cached).

Usage: python src/build_features.py [--data data/telecomts] [--out data/features.npz]
"""
import argparse
import os
import time

import numpy as np

from kpidrift import (APPS, load_anomaly_windows, load_normal_windows,
                      level_features, residual_features)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="data/features.npz")
    args = ap.parse_args()
    t0 = time.time()
    normal = load_normal_windows(args.data)
    anoms = load_anomaly_windows(args.data)
    out = {}
    for (regime, app), X in normal.items():
        out[f"normal|{regime}|{app}|R"] = residual_features(X)
        out[f"normal|{regime}|{app}|L"] = level_features(X)
    XA = np.stack([a["X"] for a in anoms])
    out["anom|R"] = residual_features(XA)
    out["anom|L"] = level_features(XA)
    out["anom|zone"] = np.array([a["zone"] for a in anoms])
    out["anom|app"] = np.array([a["app"] for a in anoms])
    out["anom|type"] = np.array([a["type"] for a in anoms])
    os.makedirs(os.path.dirname(args.out) or ".", exist_ok=True)
    np.savez_compressed(args.out, **out)
    n_norm = sum(len(X) for X in normal.values())
    print(f"normal windows: {n_norm}  anomaly windows: {len(anoms)}  apps: {APPS}")
    for (regime, app), X in sorted(normal.items()):
        print(f"  {regime:7s} {app:8s} {len(X):4d} windows")
    print(f"saved {args.out} in {time.time() - t0:.1f}s")


if __name__ == "__main__":
    main()
