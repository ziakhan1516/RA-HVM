# RA-HVM — Region-Aware Hilbert-Ordered Vision Mamba for Radiology Report Generation

Implementation of *Region-Aware Hilbert-Ordered Vision Mamba for Radiology Report Generation*, with
the configurations and measured outputs of the controlled experiments. RA-HVM generates the **Findings** section of a chest X-ray report from three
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

**Which results come from this code?** The article reports two settings. The *controlled* setting
(Tables 3–5, 7, 8, S3, S4, S6 and S10) was produced with this repository, and
[`results/README.md`](results/README.md) links each table to its files. The *full-schedule* setting
(Tables 1, 2, 6, S5, S7 and S9) comes from an earlier code base that is not included. This
implementation was written from the description of the method and does not reach those scores: BLEU-4
on IU X-Ray is 0.156 here and 0.231 there.

---

## 1. Installation

```bash
git clone https://github.com/ziakhan1516/RA-HVM.git && cd RA-HVM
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

| Article | Configuration file | Backbone | Detector |
|---|---|---|---|
| Configuration A | `configs/iu_xray_full.yaml` | released ARM weights, no Stage 1 | no lesion training |
| Configuration B | `configs/iu_xray_final.yaml` | Stage 1 on IU X-Ray (30 epochs) | trained on ChestX-Det |
| A with the lesion-trained detector | `configs/iu_xray_cxdet.yaml` | released ARM weights | trained on ChestX-Det |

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

The generated reports of all our runs are in `results/predictions/`. To score them without training
anything, add the reference reports from your own copy of IU X-Ray:

```bash
python scripts/fill_references.py --runs config_A r2gen            # -> runs/predictions/
python scripts/significance.py --pred runs/predictions/config_A.json \
    --compare runs/predictions/r2gen.json --iters 1000 --normalize
envs/metrics/bin/python scripts/per_disease_report.py --pred runs/predictions/config_A.json \
    --compare runs/predictions/r2gen.json --names RA-HVM R2Gen --out runs/per_disease.json
python scripts/view_check.py       # frontal and lateral inputs; needs no data
```

The R2Gen baseline is described in [`baselines/r2gen`](baselines/r2gen/README.md).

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

Run-to-run variance is not negligible on IU X-Ray: in the seven settings that we repeated with three
seeds, BLEU-4 differed by 0.027 to 0.056 between seeds of the same setting. Compare any ablation
against that spread:

```bash
bash scripts/run_seed_replicates.sh      # 21 runs; needs run_ordering.sh hilbert and raster first
python scripts/aggregate_seeds.py        # means, SDs and Welch t-tests from results/run_summary.json
```

In these runs, neither Hilbert ordering nor the regional branch improved the scores (Table 7).

**Known problem: the alignment phase.** In all 31 runs, the validation matching loss stayed at the value of
a model that ignores its input (0.637), and on the test set the matching head separated matched from
mismatched image–report pairs with an AUC of only 0.51 to 0.58 (0.5 is guessing). Check this before training the report generator:

```bash
python scripts/alignment_check.py --config configs/iu_xray_full.yaml \
    --ckpt checkpoints/runs/iu_xray/representation/rahvm_representation_best.pth
```

## 8. Repository layout

```
rahvm/models/     HO-VMamba backbone, selective scan, region branch, Q-Former, RA-HVM
rahvm/engine/     training loops, evaluation, mode-collapse and visual-dependence checks
rahvm/data/       IU X-Ray / R2Gen-json / parquet datasets, R2Gen report cleaning
rahvm/utils/      generalized Hilbert ordering, metrics
scripts/          data prep, the three stages, evaluation, grounding, ablations, benchmarks
configs/          IU X-Ray (small / full / final / cxdet / stage 1), MIMIC-CXR, CheXpert Plus
baselines/        changes to R2Gen and its prediction script
results/          measured outputs of the controlled setting, with the generated reports of every run
tests/            unit tests (ordering bijectivity, scan correctness, causality, shapes)
```

## 9. Notes and limitations

* Generation metrics on IU X-Ray should always be read together with `unique_preds` /
  `distinct_ratio`, which `evaluate.py` reports: undertrained report generators collapse onto
  one template sentence while BLEU/CIDEr still look plausible.
* The detector is trained on ChestX-Det here, not VinDr-CXR (credentialed); detector mAP and
  any downstream regional numbers differ from the full-schedule setting accordingly.
* RA-HVM reads the first listed image of a study (`num_images: 1`). In 57 of the 590 test studies this is
  a lateral view; see `scripts/view_check.py`.
* In configuration A, 47 distinct reports were generated for the 590 test studies, and most abnormal
  findings were missed (Table 4). This code is for research and must not be used for diagnosis.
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
