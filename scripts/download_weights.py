"""Download pretrained weights + the small IU X-Ray smoke-test split from HuggingFace."""
import argparse, os, sys
from huggingface_hub import hf_hub_download, snapshot_download

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
PRE = os.path.join(ROOT, "checkpoints", "pretrained")
DATA = os.path.join(ROOT, "data")

# (repo_id, filename or None for snapshot, local subdir, note)
WEIGHTS = {
    "arm_large": ("OliverRen/ARM", "ARM-PT-L.pth", "arm", "HO-VMamba-Large init (d=1024, depth=24), 1.13GB"),
    "arm_base":  ("OliverRen/ARM", "ARM-PT-B.pth", "arm", "HO-VMamba-Base init (d=768, depth=12), 320MB"),
    "bert":      ("google-bert/bert-base-uncased", None, "bert-base-uncased", "Q-Former init"),
    "clinicalbert": ("emilyalsentzer/Bio_ClinicalBERT", None, "Bio_ClinicalBERT", "frozen text encoder"),
    "gpt2":      ("openai-community/gpt2", None, "gpt2", "report decoder"),
}
ALLOW = ["*.json", "*.txt", "*.safetensors", "*.model", "*.bin"]
# Bio_ClinicalBERT ships only pytorch_model.bin (no safetensors), hence "*.bin".


def fetch(key):
    repo, fname, sub, note = WEIGHTS[key]
    dst = os.path.join(PRE, sub)
    os.makedirs(dst, exist_ok=True)
    print(f"[{key}] {repo} -> {dst}  ({note})", flush=True)
    if fname:
        p = hf_hub_download(repo_id=repo, filename=fname, local_dir=dst)
    else:
        p = snapshot_download(repo_id=repo, local_dir=dst, allow_patterns=ALLOW)
    print(f"  done: {p}", flush=True)
    return p


def fetch_iu_xray_small():
    os.makedirs(DATA, exist_ok=True)
    print("[iu_xray_small] simwit/iu-xray (83MB parquet)", flush=True)
    p = hf_hub_download(repo_id="simwit/iu-xray", filename="data/test-00000-of-00001.parquet",
                        repo_type="dataset", local_dir=os.path.join(DATA, "iu_xray_small"))
    print(f"  done: {p}", flush=True)
    return p


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--only", nargs="*", default=None,
                    help=f"subset of {list(WEIGHTS)+['iu_xray_small']}")
    a = ap.parse_args()
    todo = a.only or (list(WEIGHTS) + ["iu_xray_small"])
    for k in todo:
        try:
            fetch_iu_xray_small() if k == "iu_xray_small" else fetch(k)
        except Exception as e:
            print(f"  FAILED {k}: {type(e).__name__}: {e}", file=sys.stderr, flush=True)
