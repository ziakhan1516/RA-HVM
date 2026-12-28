# R2Gen baseline

R2Gen was retrained with its public code (https://github.com/zhjohnchan/R2Gen, commit `e8cd3cf`) on the
same IU X-Ray split as RA-HVM.

* `r2gen.patch` holds our changes: validation every `--eval_period` epochs, no scoring of the test split
  during training (`--skip_test 1`), and two fixes for current library versions. Apply it inside the R2Gen
  folder with `git apply --ignore-whitespace ../baselines/r2gen/r2gen.patch`.
* `predict.py` writes the test reports of the checkpoint with the best validation BLEU-4 in the format used
  by the scripts of this repository.

The seed was 9223, training ran for 100 epochs, and epoch 25 was selected on the validation split. R2Gen
reads an `annotation.json` with the splits `train`, `val` and `test`; the records are the ones in
`data/iu_xray_full/*.jsonl`. R2Gen uses both images of a study.
