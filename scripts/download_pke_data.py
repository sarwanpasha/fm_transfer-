"""
Download the public scPerturb screens used by the PKE pipeline.

Writes files under $FMTRANSFER_ROOT/data/ (or ./data if FMTRANSFER_ROOT is unset):

  NormanWeissman2019_filtered.h5ad
  WesselsSatija2023.h5ad
  TianKampmann2019_iPSC.h5ad
  TianKampmann2019_day7neuron.h5ad
  scperturb/JoungZhang2023_combinatorial.h5ad   (held-out screen; optional)

Source: scPerturb Zenodo record 13350497
  https://zenodo.org/records/13350497

Usage:
  export FMTRANSFER_ROOT=<path/to/workdir>
  python scripts/download_pke_data.py
  python scripts/download_pke_data.py --held-out
"""
import argparse
import hashlib
import os
import sys
import urllib.request

ROOT = os.environ.get("FMTRANSFER_ROOT", os.path.abspath("."))
DEST = os.path.join(ROOT, "data")
ZENODO = "https://zenodo.org/records/13350497/files/{name}?download=1"

FILES = {
    "NormanWeissman2019_filtered.h5ad": "c870e6967d91c017d9da827bab183cd6",
    "WesselsSatija2023.h5ad": "6897bfdcda928a678208fecf4eeb282e",
    "TianKampmann2019_iPSC.h5ad": "8279484264b513fd0419dacdc639ecef",
    "TianKampmann2019_day7neuron.h5ad": "74074e99e8e7c5a6297b6a684b72d754",
}
HELD_OUT = {
    "scperturb/JoungZhang2023_combinatorial.h5ad": (
        "JoungZhang2023_combinatorial.h5ad",
        "e3d5f50d228b4d90652b6146e97c605c",
    ),
}


def md5_file(path):
    h = hashlib.md5()
    with open(path, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    return h.hexdigest()


def fetch(rel_path, zenodo_name, expected_md5):
    path = os.path.join(DEST, rel_path)
    os.makedirs(os.path.dirname(path), exist_ok=True)
    url = ZENODO.format(name=zenodo_name)
    if not os.path.exists(path):
        print(f"[pke-data] downloading {zenodo_name}", flush=True)
        urllib.request.urlretrieve(url, path)
    else:
        print(f"[pke-data] already present: {rel_path}", flush=True)
    digest = md5_file(path)
    status = "OK" if digest == expected_md5 else f"MISMATCH: {digest}"
    print(f"[pke-data] {rel_path} md5 {status}", flush=True)
    if digest != expected_md5:
        raise SystemExit(f"checksum mismatch for {rel_path}")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--held-out", action="store_true",
                   help="also download JoungZhang2023_combinatorial.h5ad")
    a = p.parse_args()
    os.makedirs(DEST, exist_ok=True)
    print(f"[pke-data] destination {DEST}", flush=True)
    for name, md5 in FILES.items():
        fetch(name, name, md5)
    if a.held_out:
        for rel, (zenodo_name, md5) in HELD_OUT.items():
            fetch(rel, zenodo_name, md5)
    print("[pke-data] DONE", flush=True)
    print("Place the Norman growth GI table at "
          f"{os.path.join(DEST, 'external', 'aax4438_tables5.xlsx')} "
          "(Table S5 of Norman et al. 2019).", flush=True)


if __name__ == "__main__":
    sys.exit(main())
