"""Chronos-2 residual features for every window of the replay, in KAC's format.

This follows KAC's own extractor (scripts/compute_chronos_residuals.py in
https://github.com/ChimanSalavati/kac-telecom-anomaly-detection): for every
step t = 20..127 of a 128-step window, Chronos-2 forecasts step t from the 20
steps before it (all 16 KPIs together, prediction length 1, quantiles 0.05,
0.5 and 0.95). Per KPI and step it keeps five numbers, in KAC's order:
  q50, x - q50, (x - q50) / width, width = q95 - q05 + eps, and +1 / -1 / 0
  for above q95 / below q05 / inside.
Output per window: (108, 16 * 5) float32, KPI-major, same as KAC's cache.

Three things had to change for KAC's script to run (the math is unchanged):
  1. the model id "amazon/chronos-2-base" does not exist on Hugging Face; the
     public Chronos-2 model is "amazon/chronos-2"
  2. KAC loads it with ChronosPipeline, the class for the first Chronos models,
     which cannot read Chronos-2 weights; BaseChronosPipeline picks the right class
  3. Chronos-2 returns quantiles shaped (tasks, KPIs, 1, 3), so KAC's line
     z = (a - q50) / width cannot broadcast; here the length-1 axis is dropped
     before the five numbers are computed
Windows are processed 8 at a time (one call per 864 forecasts).

The windows are the same ones the stand-in test uses (src/kpidrift.py):
non-overlapping 128-step windows of each normal recording, and the labeled
TelecomTS anomaly windows.

Usage:
  python src/kac_residuals.py --job A-YouTube      # one group, saves data/kac/resid_<job>.npy
  python src/kac_residuals.py --list               # all jobs and whether they are done
"""
import argparse
import os
import time

import numpy as np

from kpidrift import APPS, load_anomaly_windows, load_normal_windows

CONTEXT = 20
QUANTILES = [0.05, 0.5, 0.95]
EPS = 1e-8
WIN_PER_CALL = 8


def jobs():
    """Ordered job list: training zone first, then anomalies, short segments, zones B and C."""
    out = [f"A-{a}" for a in APPS] + ["anom-0", "anom-1", "short"]
    out += [f"B-{a}" for a in APPS] + [f"C-{a}" for a in APPS]
    return out


SHORT = [(r, a) for r in ["A_busy", "B_busy", "C_busy", "moving"] for a in APPS]


def job_windows(job, data_dir):
    """Return (X, keys) for one job: X is (n, 128, 16) float32, keys name each window."""
    if job.startswith("anom"):
        A = load_anomaly_windows(data_dir)
        X = np.stack([a["X"] for a in A]).astype(np.float32)
        half = (len(X) + 1) // 2
        sl = slice(0, half) if job == "anom-0" else slice(half, len(X))
        idx = np.arange(len(X))[sl]
        return X[sl], np.array([f"anom|{i}" for i in idx])
    N = load_normal_windows(data_dir)
    if job == "short":
        Xs, keys = [], []
        for r, a in SHORT:
            Xs.append(N[(r, a)])
            keys += [f"normal|{r}|{a}|{i}" for i in range(len(N[(r, a)]))]
        return np.concatenate(Xs).astype(np.float32), np.array(keys)
    zone, app = job.split("-")
    X = N[(zone, app)]
    return X.astype(np.float32), np.array([f"normal|{zone}|{app}|{i}" for i in range(len(X))])


def residual_block(pipe, Xw):
    """KAC's five residual numbers for a batch of windows Xw (w, 128, 16) -> (w, 108, 80)."""
    w, T, K = Xw.shape
    n = T - CONTEXT
    ctx = np.stack([Xw[:, t - CONTEXT:t, :].transpose(0, 2, 1) for t in range(CONTEXT, T)], axis=1)
    ctx = ctx.reshape(w * n, K, CONTEXT)                       # one task = 16 KPIs x 20 steps
    q, _ = pipe.predict_quantiles(ctx, prediction_length=1, quantile_levels=QUANTILES, batch_size=256)
    q = np.stack([np.asarray(x, dtype=np.float32) for x in q]) if isinstance(q, list) else np.asarray(q)
    q = q.reshape(w, n, K, 3)                                  # drop the length-1 prediction axis
    q05, q50, q95 = q[..., 0], q[..., 1], q[..., 2]
    a = Xw[:, CONTEXT:, :]
    width = q95 - q05 + EPS
    feats = np.stack([q50, a - q50, (a - q50) / width, width,
                      (a > q95).astype(np.float32) - (a < q05).astype(np.float32)], axis=-1)
    return feats.reshape(w, n, K * 5).astype(np.float32)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--job")
    ap.add_argument("--list", action="store_true")
    ap.add_argument("--data", default="data/telecomts")
    ap.add_argument("--out", default="data/kac")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--model", default="amazon/chronos-2")
    args = ap.parse_args()
    os.makedirs(args.out, exist_ok=True)
    if args.list:
        for j in jobs():
            print(j, "done" if os.path.exists(os.path.join(args.out, f"resid_{j}.npy")) else "todo")
        return
    path = os.path.join(args.out, f"resid_{args.job}.npy")
    if os.path.exists(path):
        print(args.job, "already done")
        return
    import torch
    from chronos import BaseChronosPipeline
    torch.set_num_threads(2)
    pipe = BaseChronosPipeline.from_pretrained(args.model, device_map=args.device)
    X, keys = job_windows(args.job, args.data)
    out = np.zeros((len(X), X.shape[1] - CONTEXT, X.shape[2] * 5), dtype=np.float32)
    t0 = time.time()
    for s in range(0, len(X), WIN_PER_CALL):
        out[s:s + WIN_PER_CALL] = residual_block(pipe, X[s:s + WIN_PER_CALL])
        if (s // WIN_PER_CALL) % 25 == 0:
            done = min(s + WIN_PER_CALL, len(X))
            print(f"{args.job}: {done}/{len(X)} windows ({(time.time() - t0) / done:.2f} s/window)", flush=True)
    assert np.isfinite(out).all(), "non-finite residuals"
    np.save(path + ".tmp.npy", out)
    os.replace(path + ".tmp.npy", path)
    np.save(os.path.join(args.out, f"keys_{args.job}.npy"), keys)
    print(f"{args.job}: saved {out.shape} in {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
