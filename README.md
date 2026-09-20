# RA-HVM — Region-Aware Hilbert-Ordered Vision Mamba for Radiology Report Generation

Reference implementation of *Region-Aware Hilbert-Ordered Vision Mamba for Radiology Report
Generation*. RA-HVM generates the **Findings** section of a chest X-ray report from three
complementary signals:

1. **HO-VMamba** — image patches reordered along a generalized Hilbert curve and encoded by
   unidirectional Visual State Space blocks (linear-time global context).
2. **A detector-guided regional branch** — a frozen Faster R-CNN (ResNet-34) proposes m = 50
   candidate lesion regions, refined by a Region Enhancement module that models inter-region
   dependencies.
3. **A Q-Former bridge** — compresses the fused global + local evidence into visual prefix
   embeddings for a GPT-2 decoder.

```
X-ray ─┬─► patch embed ─► Hilbert reorder ─► VSS blocks ──► Z_m (196 × d) ─┐
       │                                                                   ├─► Z_v ─► Q-Former ─► GPT-2 ─► report
       └─► Faster R-CNN (frozen) ─► RoI pool ─► Region Enhance ─► Z_r ─────┘
```

---

## 1. Installation

```bash
git clone <this repo> && cd EACL-2026
python -m venv .venv && source .venv/bin/activate      # Python 3.10+
pip install -r requirements.txt
```

Optional but recommended on Linux + CUDA (≈5× faster scan; the code falls back to an exact
pure-PyTorch selective scan automatically):

```bash
pip install causal-conv1d>=1.2 mamba-ssm>=2.0
```

The clinical scorers (`radgraph`, `f1chexbert`) currently require `transformers<5`. If your
main environment has transformers 5, create a small side environment for scoring only:

```bash
python -m venv envs/metrics
envs/metrics/bin/pip install "transformers==4.46.3" "tokenizers<0.21" radgraph f1chexbert RaTEScore bert-score
echo $(python -c "import site;print(site.getsitepackages()[0])") > envs/metrics/lib/python*/site-packages/_base_env.pth
```

## 2. Data and pretrained weights

```bash
python scripts/download_weights.py          # ARM backbone init, BERT, ClinicalBERT, GPT-2 (~2.7 GB)
python scripts/prepare_iu_xray.py           # IU X-Ray, standard R2Gen split (2069/296/590)
```

This yields `data/iu_xray_full/{train,val,test}.jsonl` and
`data/iu_xray_full/images/<study>/<view>.png`.

**Lesion detector (optional, recommended).** The paper pretrains the detector on VinDr-CXR,
which requires credentialed PhysioNet access. ChestX-Det (Apache-2.0) is an open substitute:

```bash
# images: http://resource.deepwise.com/ChestX-Det/{train,test}_data.zip  -> data/chestx_det/{train,test}
# labels: ChestX_Det_{train,test}.json from github.com/Deepwise-AILab/ChestX-Det-Dataset
python scripts/train_detector_chestxdet.py --root data/chestx_det --epochs 50 \
    --out checkpoints/pretrained/detector_chestxdet_resnet34.pth
```

Without a trained detector the pipeline still runs, using an ImageNet-initialised detector.

## 3. Quick check (a few minutes)

```bash
pytest tests/ -q                                    # 30 unit tests
python scripts/smoke_test.py --config configs/iu_xray_small.yaml   # 8 end-to-end checks
```

## 4. Training

The three stages of the paper, in order. Stage 1 is optional but is what makes the backbone
radiology-specific.

```bash
# Stage 1 — autoregressive pre-training of HO-VMamba (Eq. 1-2)
python scripts/pretrain_stage1.py --config configs/iu_xray_stage1.yaml --epochs 30

# Stage 2 — representation learning: L_ITC + L_ITM + L_ITG, 16 queries
python scripts/train_rahvm.py --config configs/iu_xray_final.yaml --stage representation

# Stage 3 — report generation: L_ITG, 64 queries, GPT-2 LM head only
python scripts/train_rahvm.py --config configs/iu_xray_final.yaml --stage generation \
    --resume checkpoints/runs/iu_xray_final/representation/rahvm_representation_best.pth
```

`configs/iu_xray_final.yaml` uses the Stage-1 backbone and the lesion-trained detector; use
`configs/iu_xray_full.yaml` for the ImageNet-initialised variant (no Stage 1 required).

Everything after Stage 2 in one command (generation → evaluation → grounding → significance):

```bash
bash scripts/run_after_rep.sh configs/iu_xray_final.yaml checkpoints/runs/iu_xray_final
```

**Important.** `model.feature_standardize: true` fits a fixed per-channel standardisation of
the frozen encoder features on the training split before Stage 2. Without it the frozen
features of different chest X-rays are nearly collinear, the Q-Former's cross-attention
collapses, and the decoder falls back on the language prior (report likelihood becomes
independent of the image). Keep it enabled.

## 5. Evaluation

```bash
# generation + NLG metrics, writes test_predictions.json
python scripts/evaluate.py --config configs/iu_xray_final.yaml \
    --ckpt checkpoints/runs/iu_xray_final/generation/rahvm_generation_best.pth \
    --out runs/test_predictions.json

# clinical metrics: BERTScore, RadGraph-F1, RaTEScore, CheXbert-14/5 precision, recall, F1
envs/metrics/bin/python scripts/score_predictions.py --pred runs/test_predictions.json

# bootstrap CIs; add --compare other.json for a paired test between two systems
python scripts/significance.py --pred runs/test_predictions.json --iters 1000 --normalize
envs/metrics/bin/python scripts/clinical_significance.py --pred runs/test_predictions.json
```

`--normalize` applies the R2Gen text normalisation (lowercase, punctuation stripped except
".") so scores are comparable with published IU X-Ray baselines.

## 6. Grounding analysis

Anatomy-guided, size-matched occlusion. Region masks come from an independent chest X-ray
anatomy segmenter (`torchxrayvision` PSPNet), never from RA-HVM's own detector:

```bash
pip install torchxrayvision
python scripts/anatomical_grounding.py --config configs/iu_xray_final.yaml \
    --ckpt checkpoints/runs/iu_xray_final/generation/rahvm_generation_best.pth --mode mask
```

Reports, with paired bootstrap CIs and permutation p-values:
* whether the decoder uses the image at all (whole-image blanking),
* the cardiac-vs-lung crossover interaction (region × sentence type),
* laterality (same side vs size-matched contralateral zone).

`scripts/occlusion_grounding.py` runs the detector-box variant (top-scoring detection vs a
size-matched control box).

## 7. Ablations and analyses

```bash
# region source: detector / saliency peaks / random boxes / none / no Region Enhancement
bash scripts/run_variants.sh configs/iu_xray_full.yaml runs/variants 12 10 \
  "full|--region-source detector" "saliency|--region-source saliency" \
  "random_boxes|--region-source random" "no_regional|--no-regional" \
  "no_region_enhancement|--no-region-enhancement"

# patch ordering: Stage 1 + both alignment stages per ordering
bash scripts/run_ordering.sh hilbert     # raster | zorder | random

# proposals m, and Eq. 12 loss weights
bash scripts/run_variants.sh configs/iu_xray_full.yaml runs/variants 12 10 \
  "m25|--num-proposals 25" "m100|--num-proposals 100" \
  "loss_x2|--loss-weights 2 2 1"

# parameters, FLOPs, latency, memory; and the linear-complexity scaling study
python scripts/benchmark.py --config configs/iu_xray_full.yaml --iters 100
python scripts/analyze_ordering.py       # training-free Hilbert/raster/Z-order geometry
```

Run-to-run variance is not negligible on IU X-Ray: three seeds of the identical configuration
span 0.021 validation ITG and 0.037 BLEU-4. Compare any ablation against that spread (add
`--seed`).

## 8. Repository layout

```
rahvm/models/     HO-VMamba backbone, selective scan, region branch, Q-Former, RA-HVM
rahvm/engine/     training loops, evaluation, mode-collapse and visual-dependence checks
rahvm/data/       IU X-Ray / R2Gen-json / parquet datasets, R2Gen report cleaning
rahvm/utils/      generalized Hilbert ordering, metrics
scripts/          data prep, the three stages, evaluation, grounding, ablations, benchmarks
configs/          IU X-Ray (small / full / final / stage 1), MIMIC-CXR, CheXpert Plus
results/          measured JSON outputs behind the reported numbers
tests/            unit tests (ordering bijectivity, scan correctness, causality, shapes)
```

## 9. Notes and limitations

* Generation metrics on IU X-Ray should always be read together with `unique_preds` /
  `distinct_ratio`, which `evaluate.py` reports: undertrained report generators collapse onto
  one template sentence while BLEU/CIDEr still look plausible.
* The detector is trained on ChestX-Det here, not VinDr-CXR (credentialed); detector mAP and
  any downstream regional numbers differ from the paper accordingly.
* MIMIC-CXR and CheXpert Plus configs are provided, but both datasets require credentialed
  access and are not downloaded by this repository.

## 10. Acknowledgements

The generalized Hilbert ("gilbert") ordering is adapted from
[jakubcerveny/gilbert](https://github.com/jakubcerveny/gilbert). The backbone follows
[ARM](https://github.com/OliverRensu/ARM), the bridge follows
[BLIP-2](https://github.com/salesforce/LAVIS), evaluation uses
[pycocoevalcap](https://github.com/salaniz/pycocoevalcap), `radgraph`, `f1chexbert`,
`RaTEScore` and `bert-score`, and the anatomy masks use
[torchxrayvision](https://github.com/mlmed/torchxrayvision). Detector pre-training uses
[ChestX-Det](https://github.com/Deepwise-AILab/ChestX-Det-Dataset) (Apache-2.0).
