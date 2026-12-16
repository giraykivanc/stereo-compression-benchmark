"""Re-evaluate INT8-QAT models from their BEST checkpoints (by KITTI-val EPE), like every other
method. Bug fixed 2026-12-11: qat_finetune.py --eval scored the in-memory LAST-epoch model,
while it saved (and every other method evaluates) the best-val checkpoint.

Replaces the int8-qat / int8-qat_sN rows in experiments/results.csv (old rows backed up to
experiments/results_qat_lastepoch.csv). One process per network (shared `models` package).

    python -m src.reeval_qat --model anynet
"""

import argparse
import csv
from datetime import datetime
from pathlib import Path

import torch

from src.compression import quantization as Q
from src.datasets.eth3d import ETH3DLowRes
from src.datasets.kitti2015 import Kitti2015
from src.datasets.middlebury import Middlebury2014Q
from src.evaluate import FIELDS, RESULTS, evaluate
from src.models.adapters import build_model
from src.utils.metrics import count_params

DATASETS = {"kitti_val": lambda: Kitti2015(split="val"), "middlebury": Middlebury2014Q, "eth3d": ETH3DLowRes}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True, choices=["anynet", "stereonet", "mobilestereonet2d"])
    args = ap.parse_args()
    m = args.model
    cands = [("int8-qat", Path(f"checkpoints/{m}/int8_qat.pth"))]
    cands += [(f"int8-qat_s{s}", Path(f"checkpoints/{m}/seeds/int8_qat_s{s}.pth")) for s in (1, 2)]
    cands = [(t, p) for t, p in cands if p.exists()]

    rows = list(csv.DictReader(open(RESULTS, newline="", encoding="utf-8")))
    tags = {t for t, _ in cands}
    old = [r for r in rows if r["model"] == m and r["tag"] in tags]
    backup = Path("experiments/results_qat_lastepoch.csv")
    with open(backup, "a", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        if f.tell() == 0:
            w.writeheader()
        w.writerows(old)

    new = []
    for tag, ck in cands:
        adapter = build_model(m).cuda()
        Q.wrap_convs(adapter.net)
        sd = torch.load(ck, map_location="cpu", weights_only=False)["model"]
        adapter.net.load_state_dict(sd, strict=True)   # weights + calibrated act ranges
        Q.set_quant(adapter.net, True)
        size = round(Q.quantized_size_mb(adapter.net), 2)
        for ds, mk in DATASETS.items():
            res = evaluate(adapter, mk())
            new.append({"date": datetime.now().strftime("%Y-%m-%d %H:%M"), "model": m, "tag": tag,
                        "dataset": ds, **{k: round(v, 3) for k, v in res.items()},
                        "params": count_params(adapter.net), "size_mb": size, "ckpt": str(ck)})
            print(tag, ds, round(res["d1_all"], 3))
        del adapter
        torch.cuda.empty_cache()

    keep = [r for r in rows if not (r["model"] == m and r["tag"] in tags)]
    with open(RESULTS, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=FIELDS)
        w.writeheader()
        w.writerows(keep + new)
    print(f"{m}: replaced {len(old)} last-epoch rows with {len(new)} best-checkpoint rows")


if __name__ == "__main__":
    main()
