# Measured outputs

All files here come from the code in this repository (controlled setting, IU X-Ray, 590 test studies).

| Article | Content | File | Script |
|---|---|---|---|
| Table 3 | RA-HVM and R2Gen | `run_summary.json` (`config_A`, `r2gen`), `sig_rahvm_vs_r2gen_norm.json`, `clinical_sig_rahvm_vs_r2gen.json` | `significance.py`, `clinical_significance.py` |
| Table 4, Table S4 | Normal and abnormal studies, results per label | `per_disease_iu_xray.json` | `per_disease_report.py` |
| Table 5 | Grounding | `grounding_config_A.json`, `grounding_config_B.json` | `anatomical_grounding.py --mode mask` |
| Table 7, Table S6 | Three seeds | `seed_replicates.json`, `run_summary.json` | `run_seed_replicates.sh`, `aggregate_seeds.py` |
| Section 3.7 | Image–report alignment | `alignment_losses.json` (all runs), `alignment_check_config_*.json` | `alignment_check.py` |
| Table 8 | Single-run sensitivity | `run_summary.json` | `run_variants.sh`, `run_ordering.sh` |
| Table S3 | View of the first image | `views/` | `view_check.py` |
| Table S8 | Geometry of the orderings | – | `analyze_ordering.py` |
| Table S10 | Computational cost | `benchmark_a5000_base.json`, `benchmark_a5000_large.json` | `benchmark.py` |

`predictions/` holds the generated reports of every run as `{study id: report}`. The reference reports are
part of IU X-Ray and are not copied here; `scripts/fill_references.py` adds them from your own download.
In `run_summary.json`, scores that start with `norm_` use the R2Gen text normalization and are the BLEU,
METEOR, ROUGE-L and CIDEr values of the article.

**Not in this folder:** Tables 1, 2, 6, S5, S7 and S9 of the article report the full-schedule setting. They
come from an earlier code base that is not part of this repository, and this implementation does not reach
those scores (BLEU-4 on IU X-Ray: 0.156 here, 0.231 there).

`ablations.json`, `ablations_detector.json`, `benchmark.json`, `collapse_check.json`,
`occlusion_grounding.json` and `significance.json` are from early small-scale tests on a subset of 569
studies. They are kept for completeness and are not used in the article.
