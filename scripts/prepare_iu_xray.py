"""Download and lay out the full IU X-Ray benchmark (standard R2Gen split).

Pulls `dz-osamu/IU-Xray` from HuggingFace (train/val/test jsonl + image.zip, ~1.1 GB),
unpacks the images and normalises the directory layout to

    data/iu_xray_full/images/<study id>/<view>.png
    data/iu_xray_full/{train,val,test}.jsonl      2069 / 296 / 590 studies

which is what `configs/iu_xray_full.yaml` expects.

    python scripts/prepare_iu_xray.py
"""
import argparse
import json
import os
import shutil
import sys
import zipfile

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
DST = os.path.join(ROOT, "data", "iu_xray_full")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--keep-zip", action="store_true", help="keep image.zip after unpacking")
    a = ap.parse_args()
    from huggingface_hub import hf_hub_download

    os.makedirs(DST, exist_ok=True)
    for f in ("train.jsonl", "val.jsonl", "test.jsonl"):
        p = hf_hub_download("dz-osamu/IU-Xray", f, repo_type="dataset", local_dir=DST)
        n = sum(1 for _ in open(p, encoding="utf-8"))
        print(f"  {f}: {n} studies")

    images = os.path.join(DST, "images")
    if not os.path.isdir(images) or not os.listdir(images):
        zp = os.path.join(DST, "image.zip")
        if not os.path.exists(zp):
            print("  downloading image.zip (~1.1 GB) ...", flush=True)
            zp = hf_hub_download("dz-osamu/IU-Xray", "image.zip", repo_type="dataset",
                                 local_dir=DST)
        print("  unpacking ...", flush=True)
        with zipfile.ZipFile(zp) as z:
            z.extractall(DST)
        # the archive carries a long absolute-looking prefix; flatten it to data/.../images
        found = None
        for dirpath, dirnames, _ in os.walk(DST):
            if os.path.basename(dirpath) == "images" and dirpath != images:
                found = dirpath
                break
        if found:
            os.makedirs(os.path.dirname(images), exist_ok=True)
            shutil.move(found, images)
            top = os.path.join(DST, "mnt")
            shutil.rmtree(top, ignore_errors=True)
        if not a.keep_zip and os.path.exists(zp):
            os.remove(zp)

    studies = len(os.listdir(images))
    rec = json.loads(open(os.path.join(DST, "test.jsonl"), encoding="utf-8").readline())
    sample = os.path.join(images, *rec["images"][0].strip("/").split("/")[-2:])
    print(f"  images: {studies} studies under {images}")
    if not os.path.exists(sample):
        print(f"  WARNING expected {sample} to exist; check the archive layout",
              file=sys.stderr)
        return 1
    print("IU X-Ray ready. Train with configs/iu_xray_full.yaml")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
