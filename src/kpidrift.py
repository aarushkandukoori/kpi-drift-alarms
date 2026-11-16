"""Core pieces: load TelecomTS windows, turn them into features, score them.

Plain-words map of this file:
  load_normal_windows   cut each normal 10 Hz log into 128-step windows (12.8 s)
  load_anomaly_windows  read the labeled anomaly windows that ship with TelecomTS
  residual_features     forecast each step from the 20 steps before it and keep
                        how far off the forecast was (the KAC-style numbers)
  level_features        plain window statistics (mean, std, min, max per KPI)
"""
import glob
import json
import os

import numpy as np
import pandas as pd

# The 16 numeric KPIs in TelecomTS (the two protocol columns are text, so we drop them).
KPIS = ["RSRP", "DL_BLER", "DL_MCS", "UL_BLER", "UL_MCS", "UL_NPRB", "UL_SNR",
        "TX_Bytes", "RX_Bytes", "Estimated_UL_Buffer", "PRBs_DL_Current",
        "PRBs_UL_Current", "PRB_Utilization_DL", "PRB_Utilization_UL",
        "UL_NumberOfPackets", "DL_NumberOfPackets"]
APPS = ["YouTube", "Twitch", "File"]
T = 128          # window length in steps (TelecomTS chunks are 128 steps at 10 Hz)
CONTEXT = 20     # forecasting context, same C = 20 that KAC uses on TelecomTS
EPS = 1e-6

# Normal regimes we stitch together. "busy" = the recordings TelecomTS labels
# "The network is congested" (still normal traffic in the dataset).
NORMAL_FILES = {
    "A": "normal/stationary/Zone_A/no_congestion/{app}/raw/metrics.csv",
    "A_busy": "normal/stationary/Zone_A/congestion/{app}/raw/metrics.csv",
    "B": "normal/stationary/Zone_B/no_congestion/{app}/raw/metrics.csv",
    "B_busy": "normal/stationary/Zone_B/congestion/{app}/raw/metrics.csv",
    "C": "normal/stationary/Zone_C/no_congestion/{app}/raw/metrics.csv",
    "C_busy": "normal/stationary/Zone_C/congestion/{app}/raw/metrics.csv",
    "moving": "normal/mobile/{app}/raw/metrics.csv",
}


def load_normal_windows(data_dir):
    """Return {(regime, app): array (n_windows, 128, 16)}, windows in time order."""
    out = {}
    for regime, pattern in NORMAL_FILES.items():
        for app in APPS:
            df = pd.read_csv(os.path.join(data_dir, pattern.format(app=app)))
            x = df[KPIS].to_numpy(dtype=np.float64)
            n = len(x) // T
            out[(regime, app)] = x[: n * T].reshape(n, T, len(KPIS))
    return out


def load_anomaly_windows(data_dir):
    """Return a list of labeled anomaly windows (dicts with zone, app, type, X)."""
    rows = []
    for path in sorted(glob.glob(os.path.join(data_dir, "anomalous/**/chunked.jsonl"), recursive=True)):
        for line in open(path):
            ch = json.loads(line)
            if not ch["anomalies"].get("exists"):
                continue
            X = np.array([ch["KPIs"][k] for k in KPIS], dtype=np.float64).T
            if X.shape != (T, len(KPIS)):
                continue
            zone = ch["labels"]["zone"]            # jammer windows are labeled zone A
            app = "YouTube" if ch["labels"]["application"].lower() == "youtube" else ch["labels"]["application"]
            rows.append({"zone": zone, "app": app, "type": ch["anomalies"]["type"], "X": X})
    return rows


def residual_features(X, chunk=400):
    """KAC-style forecast-residual features, summarized per window.

    For every step t >= 20 we "forecast" it from the 20 steps before it, using
    the 5%, 50% and 95% quantiles of those 20 values (a naive forecaster that
    stands in for Chronos-2). Like KAC (paper eq. 3-4) we keep five numbers per
    KPI and step: r = x - q50, m- = x - q05, m+ = q95 - x, w = q95 - q05 and
    the relative error |r| / (|x| + eps). Per window we keep the mean and std of
    each over the 108 forecast steps, plus the share of steps outside [q05, q95].
    Output: (n_windows, 16 * 5 * 2 + 16) = (n, 176).
    """
    feats = []
    for s in range(0, len(X), chunk):
        x = X[s:s + chunk]
        ctx = np.lib.stride_tricks.sliding_window_view(x, CONTEXT, axis=1)[:, : T - CONTEXT]
        q05, q50, q95 = np.quantile(ctx, [0.05, 0.5, 0.95], axis=-1)
        tgt = x[:, CONTEXT:, :]
        r = tgt - q50
        chans = [r, tgt - q05, q95 - tgt, q95 - q05, np.abs(r) / (np.abs(tgt) + EPS)]
        outside = ((tgt > q95) | (tgt < q05)).mean(axis=1)
        parts = [c.mean(axis=1) for c in chans] + [c.std(axis=1) for c in chans] + [outside]
        feats.append(np.concatenate(parts, axis=1))
    return np.concatenate(feats, axis=0)


def level_features(X):
    """Plain per-window KPI statistics (keeps the absolute operating level)."""
    return np.concatenate([X.mean(axis=1), X.std(axis=1), X.min(axis=1), X.max(axis=1)], axis=1)


def residual_feature_names():
    ch = ["r", "m_minus", "m_plus", "w", "rel_err"]
    names = [f"mean_{c}_{k}" for c in ch for k in KPIS] + [f"std_{c}_{k}" for c in ch for k in KPIS]
    return names + [f"outside_{k}" for k in KPIS]


def level_feature_names():
    return [f"{s}_{k}" for s in ["mean", "std", "min", "max"] for k in KPIS]
