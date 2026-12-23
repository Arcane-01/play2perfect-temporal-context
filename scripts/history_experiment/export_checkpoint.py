"""Make a release copy of a finetuned checkpoint: drop the per-env runtime buffers (last obs, LSTM
states, episode counters, ~60% of the file) and keep the weights, optimizer, normalizer and counters,
so the copy still evaluates identically and can be finetuned further.

    python scripts/history_experiment/export_checkpoint.py --in runs/.../last/model.pth \
        --out pretrained_memory/hist12_tight_insertion/model.pth
"""

import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pad_checkpoint import RUNTIME_KEYS  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--in", dest="inp", required=True)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()

    ckpt = torch.load(args.inp, map_location="cpu", weights_only=False)
    w = ckpt[0] if isinstance(ckpt, dict) and 0 in ckpt else ckpt
    for k in RUNTIME_KEYS:
        w.pop(k, None)
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    torch.save(ckpt, args.out)
    print(f"{args.inp} -> {args.out} ({Path(args.out).stat().st_size / 1e6:.0f} MB)")


if __name__ == "__main__":
    main()
