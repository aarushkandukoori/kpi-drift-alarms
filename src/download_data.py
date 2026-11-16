"""Download the parts of TelecomTS this demo uses (about 200 MB).

TelecomTS (Feng et al., arXiv:2510.06063) is a public 5G testbed dataset on
Hugging Face (AliMaatouk/TelecomTS, MIT license). We only need:
  - the raw 10 Hz KPI logs (metrics.csv) for the normal scenarios
  - the labeled anomaly windows (chunked.jsonl) for the anomalous scenarios

Usage: python src/download_data.py [--out data/telecomts]
Files that already exist are skipped.
"""
import argparse
import os
import urllib.request

BASE = "https://huggingface.co/datasets/AliMaatouk/TelecomTS/resolve/main/"
APPS = ["YouTube", "Twitch", "File"]


def wanted_files():
    files = []
    for app in APPS:
        for zone in ["Zone_A", "Zone_B", "Zone_C"]:
            for cong in ["no_congestion", "congestion"]:
                files.append(f"normal/stationary/{zone}/{cong}/{app}/raw/metrics.csv")
            files.append(f"anomalous/synthetic/{zone}/{app}/processed/chunked.jsonl")
        files.append(f"normal/mobile/{app}/raw/metrics.csv")
        files.append(f"anomalous/jammer/{app}/processed/chunked.jsonl")
    return files


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/telecomts")
    args = ap.parse_args()
    for rel in wanted_files():
        dest = os.path.join(args.out, rel)
        if os.path.exists(dest) and os.path.getsize(dest) > 0:
            continue
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        print("downloading", rel, flush=True)
        urllib.request.urlretrieve(BASE + rel, dest + ".part")
        os.replace(dest + ".part", dest)
    print("TelecomTS files ready in", args.out)


if __name__ == "__main__":
    main()
