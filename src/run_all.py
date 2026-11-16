"""Stream normal TelecomTS traffic through a detector and count false alarms.

One stream per app (YouTube, Twitch, File), in this time order:
  Zone A | Zone A busy | Zone A | Zone B | Zone B busy | Zone B |
  Zone C | Zone C busy | Zone C | Moving
Every window in it is labeled normal by TelecomTS. We also slip in labeled
TelecomTS anomaly windows from the same zone (4% of windows, plus one burst of
15 in a row per zone) so we can see what each upkeep rule costs in detection.

The detector is trained and its alert threshold is set ONCE, on the first part
of the Zone A recording, at a 2.5% false-alarm rate on normal windows (the
operating point in the KAC paper). Then each upkeep rule runs on the stream:
  frozen    never change anything (the paper's protocol)
  periodic  every 100 windows (about 21 minutes), re-center the inputs on the
            last 100 windows and re-set the threshold on them
  gated     do the same re-fit on the last 50 windows, but only when those 50
            windows had far more alarms than a 2.5% rate allows (binomial p < 0.001)
  rolling   keep the model, set the threshold to the 97.5th percentile of the
            last 100 scores
  context   keep the model, keep one threshold per KNOWN context (zone, load or
            mobility label): set it from the first 50 windows of a new context and
            reuse it when that context comes back
"Re-fit" never uses labels: the recent windows may contain anomalies.

Usage: python src/run_all.py [--features data/features.npz] [--out results]
"""
import argparse
import os
import time

import numpy as np
import pandas as pd
from scipy.stats import binom
from sklearn.ensemble import IsolationForest
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score

from kpidrift import APPS

SEEDS = [42, 123, 456, 789, 1337]   # same five seeds the KAC paper uses
FPR = 0.025                         # 2.5% false alarms on normal windows = 25 per 1,000
N_FIT, N_CAL = 312, 117             # Zone A windows 0-311 train, 312-428 set the threshold
ANOM_RATE, BURST = 0.04, 15
WIN_S = 12.8                        # one window = 128 steps at 10 Hz
PERIOD, BUF = 100, 100              # periodic refit: every 100 windows, on the last 100
GATE_N = 50                         # gated refit: look at the last 50 windows
GATE_K = int(min(k for k in range(1, GATE_N + 1) if binom.sf(k - 1, GATE_N, FPR) < 1e-3))
CTX_WARM = 50                       # context rule: threshold from the first 50 windows of a new context
BLOCK = 25                          # time-series figure: false alarms per block of 25 normal windows
SIGMA_FLOOR = 0.1                   # never shrink a feature's scale below 10% of its training scale
REFIT_MODE = "center"               # "center" (default) or "center_scale"; set with --refit-mode
STRATEGIES = ["frozen", "periodic", "gated", "rolling", "context"]


def features(F, kind, key):
    if kind == "RL":
        return np.concatenate([F[key + "|R"], F[key + "|L"]], axis=1)
    return F[key + "|" + kind]


class Detector:
    """Standardize the inputs, then score with logistic regression or Isolation Forest."""

    def __init__(self, scorer, seed):
        self.scorer, self.seed = scorer, seed

    def train(self, X_norm, X_anom):
        self.mu, self.sd = X_norm.mean(0), X_norm.std(0) + 1e-9
        self.sd_train = self.sd.copy()
        z = (X_norm - self.mu) / self.sd
        if self.scorer == "LR":
            za = (X_anom - self.mu) / self.sd
            y = np.r_[np.zeros(len(z)), np.ones(len(za))]
            self.model = LogisticRegression(C=1.0, class_weight="balanced", max_iter=5000).fit(np.r_[z, za], y)
        else:
            self.model = IsolationForest(n_estimators=200, random_state=self.seed).fit(z)

    def score(self, X):
        z = (X - self.mu) / self.sd
        if self.scorer == "LR":
            return self.model.decision_function(z)
        return -self.model.score_samples(z)

    def get_state(self):
        return (self.mu.copy(), self.sd.copy(), self.model)

    def set_state(self, st):
        self.mu, self.sd, self.model = st[0].copy(), st[1].copy(), st[2]

    def refit(self, X_recent):
        """Label-free refit on recent windows: re-center the inputs (and, in the
        "center_scale" variant, re-scale them; for IF also grow a new forest),
        then return a new threshold at the 97.5th percentile of the recent scores."""
        self.mu = X_recent.mean(0)
        if REFIT_MODE == "center_scale":
            self.sd = np.maximum(X_recent.std(0), SIGMA_FLOOR * self.sd_train)
        if self.scorer == "IF":
            z = (X_recent - self.mu) / self.sd
            self.model = IsolationForest(n_estimators=200, random_state=self.seed).fit(z)
        return np.quantile(self.score(X_recent), 1 - FPR)


def build_stream(F, kind, app, rng, test_pool):
    """Return stream features plus a per-window label table, in time order."""
    A = features(F, kind, f"normal|A|{app}")[N_FIT + N_CAL:]
    B = features(F, kind, f"normal|B|{app}")
    C = features(F, kind, f"normal|C|{app}")
    half = lambda X: (X[: len(X) // 2], X[len(X) // 2:])
    (A1, A2), (B1, B2), (C1, C2) = half(A), half(B), half(C)
    busy = {z: features(F, kind, f"normal|{z}_busy|{app}") for z in "ABC"}
    moving = features(F, kind, f"normal|moving|{app}")
    segs = [("A", A1), ("A_busy", busy["A"]), ("A", A2), ("B", B1), ("B_busy", busy["B"]), ("B", B2),
            ("C", C1), ("C_busy", busy["C"]), ("C", C2), ("moving", moving)]
    XA = features(F, kind, "anom")
    atype = F["anom|type"]
    # inserts[(segment, position)] = list of (anomaly window id, is_burst)
    inserts = {}
    for zone in "ABC":
        pool = list(rng.permutation(test_pool[(zone, app)]))
        # one burst of 15 windows of a single anomaly type (a lasting incident)
        counts = pd.Series(atype[pool]).value_counts()
        big = sorted(t for t, c in counts.items() if c >= BURST)
        btype = rng.choice(big) if big else None
        burst_ids = [i for i in pool if btype is None or atype[i] == btype][:BURST]
        pool = [i for i in pool if i not in set(burst_ids)]
        zone_segs = [i for i, (name, _) in enumerate(segs) if name == zone]
        lens = np.array([len(segs[i][1]) for i in zone_segs])
        # the burst goes somewhere in the middle of the zone's second segment
        s2 = zone_segs[1]
        bpos = int(rng.integers(int(0.3 * lens[1]), int(0.7 * lens[1])))
        inserts.setdefault((s2, bpos), []).extend((i, 1) for i in burst_ids)
        # sparse anomalies: 4% of the zone's normal windows, at random spots
        n_sparse = int(round(ANOM_RATE * lens.sum()))
        for i in pool[:n_sparse]:
            j = rng.choice(len(lens), p=lens / lens.sum())
            pos = int(rng.integers(0, lens[j] + 1))
            inserts.setdefault((zone_segs[j], pos), []).append((i, 0))
    rows, Xs = [], []
    for seg_id, (name, X) in enumerate(segs):
        for k in range(len(X) + 1):
            for i, is_burst in inserts.get((seg_id, k), []):
                Xs.append(XA[i]); rows.append((name, seg_id, 1, is_burst, atype[i]))
            if k < len(X):
                Xs.append(X[k]); rows.append((name, seg_id, 0, 0, ""))
    lab = pd.DataFrame(rows, columns=["phase", "segment", "is_anom", "in_burst", "anom_type"])
    return np.array(Xs), lab


def run_strategy(det, thr0, Xs, lab, strategy, cal_scores):
    """Walk the stream window by window. Returns scores, thresholds, alerts, refit flags."""
    det = det_copy(det)
    n = len(Xs)
    scores, thrs = np.zeros(n), np.zeros(n)
    alerts, refits = np.zeros(n, bool), np.zeros(n, bool)
    thr = thr0
    hist = list(cal_scores[-BUF:])            # rolling rule starts from calibration scores
    last_refit = -10**9
    saved = {"A": thr0}                       # context rule: one threshold per known context
    cur_ctx, warm_start = "A", None
    s_cache = det.score(Xs)                   # scores under the current state (recomputed after refits)
    for t in range(n):
        ctx = lab.phase.iat[t]
        if strategy == "context" and ctx != cur_ctx:
            cur_ctx = ctx
            if ctx in saved:                  # a context we have seen: reuse its threshold
                thr, warm_start = saved[ctx], None
            else:                             # new context: keep the old threshold while we collect 50 windows
                warm_start = t
        if strategy == "rolling":
            thr = np.quantile(hist[-BUF:], 1 - FPR)
        s = s_cache[t]
        scores[t], thrs[t] = s, thr
        alerts[t] = s > thr
        hist.append(s)
        # updates that happen after window t is scored
        if strategy == "periodic" and t >= BUF - 1 and (t + 1) % PERIOD == 0:
            thr = det.refit(Xs[t + 1 - BUF: t + 1]); s_cache[t + 1:] = det.score(Xs[t + 1:]); refits[t] = True
        elif strategy == "gated" and t >= GATE_N - 1 and t - last_refit >= GATE_N:
            if alerts[t + 1 - GATE_N: t + 1].sum() >= GATE_K:
                thr = det.refit(Xs[t + 1 - GATE_N: t + 1]); s_cache[t + 1:] = det.score(Xs[t + 1:])
                refits[t] = True; last_refit = t
        elif strategy == "context" and warm_start is not None and t - warm_start + 1 == CTX_WARM:
            thr = np.quantile(s_cache[warm_start: t + 1], 1 - FPR)   # model untouched, threshold only
            refits[t] = True; warm_start = None
            saved[cur_ctx] = thr
    return scores, thrs, alerts, refits


def det_copy(det):
    d = Detector(det.scorer, det.seed)
    d.mu, d.sd, d.sd_train, d.model = det.mu.copy(), det.sd.copy(), det.sd_train.copy(), det.model
    return d


def summarize(lab, alerts, refits, scores, buf_len=0):
    out = []
    # refits whose training buffer (the last buf_len windows) contained burst (incident) windows
    cum = np.cumsum((lab.in_burst == 1).to_numpy())
    rf_idx = np.where(refits)[0]
    rf_burst = np.zeros(len(lab), bool)
    for t in rf_idx:
        lo = t - buf_len
        rf_burst[t] = (cum[t] - (cum[lo] if lo >= 0 else 0)) > 0
    for phase in ["A", "A_busy", "B", "B_busy", "C", "C_busy", "moving", "ALL"]:
        m = np.ones(len(lab), bool) if phase == "ALL" else (lab.phase == phase).to_numpy()
        norm = m & (lab.is_anom == 0).to_numpy()
        sparse = m & (lab.is_anom == 1).to_numpy() & (lab.in_burst == 0).to_numpy()
        burst = m & (lab.in_burst == 1).to_numpy()
        b_al = alerts[burst]
        out.append({
            "phase": phase,
            "n_normal": int(norm.sum()), "false_alerts": int(alerts[norm].sum()),
            "n_sparse": int(sparse.sum()), "sparse_hits": int(alerts[sparse].sum()),
            "n_burst": int(burst.sum()), "burst_hits": int(b_al.sum()),
            "burst_delay_windows": (int(np.argmax(b_al)) if b_al.any() else (BURST if burst.any() else -1)),
            "refits": int(refits[m].sum()),
            "refits_on_burst": int(rf_burst[m].sum()),
            # ranking quality inside this phase (normal windows vs all anomaly windows), threshold-free
            "auroc": (float(roc_auc_score(np.r_[np.zeros(norm.sum()), np.ones((sparse | burst).sum())],
                                          np.r_[scores[norm], scores[sparse | burst]]))
                      if (sparse | burst).any() else np.nan),
        })
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--out", default="results")
    ap.add_argument("--kinds", nargs="+", default=["R", "L", "RL"])
    ap.add_argument("--scorers", nargs="+", default=["LR", "IF"])
    ap.add_argument("--seeds", nargs="+", type=int, default=SEEDS)
    ap.add_argument("--refit-mode", choices=["center", "center_scale"], default="center")
    args = ap.parse_args()
    global REFIT_MODE
    REFIT_MODE = args.refit_mode
    os.makedirs(args.out, exist_ok=True)
    F = np.load(args.features)
    t0 = time.time()
    summary, perwin, blocks, normal_alerts = [], [], [], {}
    print(f"gate: refit when >= {GATE_K} of the last {GATE_N} windows alarm "
          f"(p = {binom.sf(GATE_K - 1, GATE_N, FPR):.5f} at a 2.5% rate)", flush=True)
    for seed in args.seeds:
        rng0 = np.random.default_rng(seed)
        # split Zone A anomaly windows (per app) into a training half and a test half
        zone, appv = F["anom|zone"], F["anom|app"]
        train_idx, test_pool = [], {}
        for app in APPS:
            idx = rng0.permutation(np.where((zone == "A") & (appv == app))[0])
            train_idx += list(idx[: len(idx) // 2])
            test_pool[("A", app)] = list(idx[len(idx) // 2:])
            for z in "BC":
                test_pool[(z, app)] = list(np.where((zone == z) & (appv == app))[0])
        for kind in args.kinds:
            Xfit = np.concatenate([features(F, kind, f"normal|A|{a}")[:N_FIT] for a in APPS])
            Xcal = np.concatenate([features(F, kind, f"normal|A|{a}")[N_FIT:N_FIT + N_CAL] for a in APPS])
            Xanom_tr = features(F, kind, "anom")[train_idx]
            streams = {}
            for app in APPS:
                streams[app] = build_stream(F, kind, app, np.random.default_rng([seed, APPS.index(app)]), test_pool)
            for scorer in args.scorers:
                det = Detector(scorer, seed)
                det.train(Xfit, Xanom_tr)
                cal_scores = det.score(Xcal)
                thr0 = np.quantile(cal_scores, 1 - FPR)
                for app in APPS:
                    Xs, lab = streams[app]
                    for strategy in STRATEGIES:
                        sc, th, al, rf = run_strategy(det, thr0, Xs, lab, strategy, cal_scores)
                        buf_len = {"periodic": BUF, "gated": GATE_N, "context": CTX_WARM}.get(strategy, 0)
                        for row in summarize(lab, al, rf, sc, buf_len):
                            row.update(seed=seed, kind=kind, scorer=scorer, app=app, strategy=strategy)
                            summary.append(row)
                        # false-alarm rate in blocks of 25 normal windows (same blocks for every seed)
                        nm = (lab.is_anom == 0).to_numpy()
                        a_n, ph_n = al[nm], lab.phase.to_numpy()[nm]
                        normal_alerts[f"{kind}|{scorer}|{strategy}|{seed}|{app}"] = a_n.astype(np.int8)
                        normal_alerts.setdefault("phase", ph_n.astype(str))
                        normal_alerts.setdefault("segment", lab.segment.to_numpy()[nm].astype(np.int8))
                        for b in range(0, len(a_n), BLOCK):
                            blocks.append({"seed": seed, "kind": kind, "scorer": scorer, "app": app,
                                           "strategy": strategy, "block_start": b, "phase": ph_n[b],
                                           "n": int(len(a_n[b:b + BLOCK])),
                                           "fa_per_1000": 1000 * float(a_n[b:b + BLOCK].mean())})
                        if seed == args.seeds[0]:
                            d = lab.copy()
                            d["t"] = np.arange(len(d)); d["score"] = sc; d["thr"] = th
                            d["alert"] = al.astype(int); d["refit"] = rf.astype(int)
                            d["seed"], d["kind"], d["scorer"], d["app"], d["strategy"] = seed, kind, scorer, app, strategy
                            perwin.append(d)
        print(f"seed {seed} done ({time.time() - t0:.0f}s)", flush=True)
    S = pd.DataFrame(summary)
    S.to_csv(os.path.join(args.out, "summary_by_run.csv"), index=False)
    pd.DataFrame(blocks).to_csv(os.path.join(args.out, "false_alarms_by_block.csv.gz"), index=False)
    np.savez_compressed(os.path.join(args.out, "normal_alerts.npz"), **normal_alerts)
    pd.concat(perwin).to_csv(os.path.join(args.out, f"per_window_seed{args.seeds[0]}.csv.gz"), index=False)
    print(f"wrote {len(S)} summary rows to {args.out} in {time.time() - t0:.0f}s")


if __name__ == "__main__":
    main()
