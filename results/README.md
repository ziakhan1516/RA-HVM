# Measured outputs

All files here come from the code in this repository (controlled setting, IU X-Ray, 590 test studies).

| Article | Content | File | Script |
|---|---|---|---|
| Tables 3 and S4 | RA-HVM and R2Gen | `run_summary.json` (`config_A`, `r2gen`), `sig_rahvm_vs_r2gen_norm.json`, `clinical_sig_rahvm_vs_r2gen.json` | `significance.py`, `clinical_significance.py` |
| Tables S5 and S7 | Normal and abnormal studies, results per label | `per_disease_iu_xray.json` | `per_disease_report.py` |
| Table S16 | Grounding | `grounding_config_A.json`, `grounding_config_B.json` | `anatomical_grounding.py --mode mask` |
| Tables S13 and S14 | Three seeds | `seed_replicates.json`, `run_summary.json` | `run_seed_replicates.sh`, `aggregate_seeds.py` |
| Note S5 | Image–report alignment | `alignment_losses.json` (all runs), `alignment_check_config_*.json` | `alignment_check.py` |
| Table S15 | Single-run sensitivity | `run_summary.json` | `run_variants.sh`, `run_ordering.sh` |
| Table S3 | View of the first image | `views/` | `view_check.py` |
| Table S11 | Geometry of the orderings | – | `analyze_ordering.py` |
| Table S17 | Computational cost | `benchmark_a5000_base.json`, `benchmark_a5000_large.json` | `benchmark.py` |

`predictions/` holds the generated reports of every run as `{study id: report}`. The reference reports are
part of IU X-Ray and are not copied here; `scripts/fill_references.py` adds them from your own download.
In `run_summary.json`, scores that start with `norm_` use the R2Gen text normalization and are the BLEU,
METEOR, ROUGE-L and CIDEr values of the article.

Tables 1, 2, 4, 5, S9, S10 and S12 of the article report the full-schedule setting, which used an earlier code base.

`ablations.json`, `ablations_detector.json`, `benchmark.json`, `collapse_check.json`,
`occlusion_grounding.json` and `significance.json` are from early small-scale tests on a subset of 569
studies. They are kept for completeness and are not used in the article.
