"""Train KAC with its own public code on the stand-ins' split, then score every window.

The model, losses, training loop, text masking and residual normalization are
KAC's own (experiments/_shared/kac_ablation.py in a clone of
https://github.com/ChimanSalavati/kac-telecom-anomaly-detection, commit 8e6ded0),
called unchanged. KAC's settings are kept: DistilBERT text encoder with its last
two blocks trained, hidden size 64, batch 16, up to 80 epochs, early stopping on
validation F1 with patience 15, alpha = beta = 1.0, head learning rate 5e-4.

What is ours is the data split, so KAC sees exactly what the stand-ins saw:
  train       Zone A windows 0-311 of each app + 80% of the stand-ins' training
              half of the Zone A anomaly windows
  validation  Zone A windows 312-428 of each app (the windows that set the alarm
              threshold) + the other 20% of that training half
Every other window (the whole replay and all other anomaly windows) is only scored.

Variants: V3 = full KAC (text + residuals + KPI-level alignment), V1 = KAC's
residual-only ablation (same model, text branch off).

Usage:
  python src/kac_train_score.py --kac-repo third_party/kac --seeds 42 --variants V3 V1
Writes results/kac/scores/<variant>_seed<seed>.npz (window keys, KAC logits) and a
JSON line per run to results/kac/train_log.jsonl.
"""
import argparse
import glob
import json
import os
import sys
import time

import numpy as np

from kpidrift import APPS

N_FIT, N_CAL = 312, 117          # same as src/run_all.py
VAL_SHARE = 0.2                  # share of the training anomalies kept for early stopping


def load_residuals(cache):
    """All residual jobs -> (keys, R) with R (n, 108, 80) float32."""
    keys, parts = [], []
    for f in sorted(glob.glob(os.path.join(cache, "resid_*.npy"))):
        job = os.path.basename(f)[len("resid_"):-len(".npy")]
        keys.append(np.load(os.path.join(cache, f"keys_{job}.npy")))
        parts.append(np.load(f, mmap_mode="r"))
    keys = np.concatenate(keys)
    R = np.concatenate([np.asarray(p) for p in parts]).astype(np.float32)
    return keys, R


def anomaly_split(F, seed):
    """Same Zone A anomaly split as src/run_all.py, then 20% of its training half for validation."""
    rng0 = np.random.default_rng(seed)
    zone, appv = F["anom|zone"], F["anom|app"]
    train_idx = []
    for app in APPS:
        idx = rng0.permutation(np.where((zone == "A") & (appv == app))[0])
        train_idx += list(idx[: len(idx) // 2])
    train_idx = np.array(train_idx)
    perm = np.random.default_rng([seed, 99]).permutation(len(train_idx))
    n_val = int(round(VAL_SHARE * len(train_idx)))
    return train_idx[perm[n_val:]], train_idx[perm[:n_val]]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kac-repo", required=True)
    ap.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 456, 789, 1337])
    ap.add_argument("--variants", nargs="+", default=["V3", "V1"])
    ap.add_argument("--cache", default="data/kac")
    ap.add_argument("--features", default="data/features.npz")
    ap.add_argument("--out", default="results/kac")
    ap.add_argument("--device", default="mps")
    ap.add_argument("--epochs", type=int, default=80)
    ap.add_argument("--patience", type=int, default=15)
    ap.add_argument("--max-train", type=int, default=0, help="debug: cap the training windows")
    args = ap.parse_args()

    sys.path.insert(0, os.path.abspath(args.kac_repo))
    import torch
    from transformers import AutoTokenizer
    from experiments._shared import kac_ablation as KA
    KA.DEVICE = args.device
    torch.set_num_threads(2)
    if args.device == "mps":
        # PyTorch's fused attention kernel on Apple GPUs refuses dropout when its inputs
        # need no gradient (DistilBERT's frozen blocks), so DistilBERT uses the plain
        # attention code there (same math as on a CUDA GPU).
        _load = KA.AutoModel.from_pretrained
        KA.AutoModel.from_pretrained = lambda *a, **k: _load(*a, **{**k, "attn_implementation": "eager"})

    keys, R_all = load_residuals(args.cache)
    pos = {k: i for i, k in enumerate(keys)}
    desc = json.load(open(os.path.join(args.cache, "descriptions.json")))
    texts_all = [KA.mask_text(desc[k]) for k in keys]          # KAC's own masking
    try:                                                        # same pattern as KAC's own code
        tok = AutoTokenizer.from_pretrained(KA.TEXT_MODEL_NAME, local_files_only=True)
    except OSError:
        tok = AutoTokenizer.from_pretrained(KA.TEXT_MODEL_NAME)
    tok_all = tok(texts_all, padding="max_length", truncation=True, max_length=KA.MAX_LEN, return_tensors="pt")
    F = np.load(args.features)
    os.makedirs(os.path.join(args.out, "scores"), exist_ok=True)
    width_cols = [k * 5 + KA.WIDTH_IDX for k in range(16)]

    for seed in args.seeds:
        tr_anom, va_anom = anomaly_split(F, seed)
        tr_keys = [f"normal|A|{a}|{i}" for a in APPS for i in range(N_FIT)] + [f"anom|{i}" for i in tr_anom]
        va_keys = [f"normal|A|{a}|{i}" for a in APPS for i in range(N_FIT, N_FIT + N_CAL)] + [f"anom|{i}" for i in va_anom]
        if args.max_train:
            tr_keys = list(np.random.default_rng(0).permutation(tr_keys)[: args.max_train])
        tr, va = np.array([pos[k] for k in tr_keys]), np.array([pos[k] for k in va_keys])
        y_tr = np.array([k.startswith("anom") for k in tr_keys], dtype=np.int64)
        y_va = np.array([k.startswith("anom") for k in va_keys], dtype=np.int64)
        # KAC's normalization: z-score every residual channel with training-split statistics
        r_mean = R_all[tr].mean(axis=(0, 1), keepdims=True)
        r_std = R_all[tr].std(axis=(0, 1), keepdims=True) + 1e-8
        Rn = ((R_all - r_mean) / r_std).astype(np.float32)
        W = np.abs(R_all[:, :, width_cols]).astype(np.float32)
        data = {"R_train": Rn[tr], "R_val": Rn[va], "R_test": Rn[va],
                "W_train": W[tr], "W_val": W[va], "W_test": W[va],
                "y_train": y_tr, "y_val": y_va, "y_test": y_va}
        sub = lambda idx: {"input_ids": tok_all["input_ids"][idx], "attention_mask": tok_all["attention_mask"][idx]}
        for vcode in args.variants:
            v = [x for x in KA.VARIANTS if x.code == vcode][0]
            t0 = time.time()
            loaders = KA.make_loaders(data, sub(tr), sub(va), sub(va), seed=seed)
            KA.set_seed(seed)
            model = KA.build_model(16, 5)
            res = KA.train_variant(model, *loaders, y_tr, variant=v, alpha_supcon=1.0, beta_kpi=1.0,
                                   lr_head=5e-4, epochs=args.epochs, patience=args.patience, seed=seed)
            t_train = time.time() - t0
            # score every window with the early-stopped model
            model.eval()
            logits = np.zeros(len(keys), dtype=np.float32)
            with torch.no_grad():
                for s in range(0, len(keys), 64):
                    ids = tok_all["input_ids"][s:s + 64].to(KA.DEVICE)
                    mask = tok_all["attention_mask"][s:s + 64].to(KA.DEVICE)
                    r = torch.tensor(Rn[s:s + 64]).to(KA.DEVICE)
                    logits[s:s + 64] = model(ids, mask, r, use_text=v.use_text)[0].float().cpu().numpy()
            mem = torch.mps.driver_allocated_memory() / 1e9 if args.device == "mps" else float("nan")
            np.savez_compressed(os.path.join(args.out, "scores", f"{vcode}_seed{seed}.npz"), keys=keys, logits=logits)
            row = {"seed": seed, "variant": vcode, "n_train": len(tr), "n_train_anom": int(y_tr.sum()),
                   "n_val": len(va), "n_val_anom": int(y_va.sum()), "epochs_run": int(res["epochs_run"]),
                   "best_val_f1": round(float(res["best_val_f1"]), 4), "val_auroc": round(float(res["auroc"]), 4),
                   "train_seconds": round(t_train), "total_seconds": round(time.time() - t0),
                   "mps_driver_gb": round(mem, 2)}
            with open(os.path.join(args.out, "train_log.jsonl"), "a") as f:
                f.write(json.dumps(row) + "\n")
            print(json.dumps(row), flush=True)
            del model
            if args.device == "mps":
                torch.mps.empty_cache()


if __name__ == "__main__":
    main()
