"""Dump R2Gen test predictions in RA-HVM's predictions format, for paired comparisons.

Loads the validation-selected checkpoint (model_best.pth), generates reports for the test
split, and pairs each with the reference cleaned exactly as RA-HVM's loader cleans it, so
both systems are scored against identical ground truth.

    cd R2Gen && python ../baselines/r2gen/predict.py <main_train.py args...> --load <model_best.pth> --out preds.json
"""
import json
import os
import re
import sys

import torch

sys.argv, extra = [a for a in sys.argv], {}
for key in ("--load", "--out"):
    if key in sys.argv:
        i = sys.argv.index(key)
        extra[key] = sys.argv[i + 1]
        del sys.argv[i:i + 2]

sys.path.insert(0, os.getcwd())                                     # the R2Gen folder
from main_train import parse_agrs                                   # noqa: E402
from models.r2gen import R2GenModel                                 # noqa: E402
from modules.dataloaders import R2DataLoader                        # noqa: E402
from modules.tokenizers import Tokenizer                            # noqa: E402

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__)))))
from rahvm.data.datasets import clean_report                        # noqa: E402


def detok(s):
    return re.sub(r"\s+([.,;:?!])", r"\1", s).strip()


def main():
    args = parse_agrs()
    torch.manual_seed(args.seed)
    tok = Tokenizer(args)
    dl = R2DataLoader(args, tok, split="test", shuffle=False)
    model = R2GenModel(args, tok).cuda().eval()
    sd = torch.load(extra["--load"], map_location="cpu", weights_only=False)
    model.load_state_dict(sd["state_dict"])
    raw = {r["id"]: r["report"] for r in json.load(open(args.ann_path))["test"]}
    out = []
    with torch.no_grad():
        for ids, images, _, _ in dl:
            pred = tok.decode_batch(model(images.cuda(), mode="sample").cpu().numpy())
            for i, p in zip(ids, pred):
                gt = " ".join(clean_report(raw[i]).split()[:60])
                out.append({"id": i, "gt": gt, "pred": detok(p)})
    json.dump({"samples": out}, open(extra["--out"], "w"), indent=2)
    print(f"{len(out)} predictions -> {extra['--out']}")


if __name__ == "__main__":
    main()
