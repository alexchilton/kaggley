# S6-11: mounted georgymamarin / asteriospanoras versions (2026-12-13)

Result: NULL.
Every kernel version of both sources has byte-identical OOF files, so no version swap exists.
The Kaggle-vs-local gap is not caused by these two sources.

## What was compared
The command form for a version is `kaggle kernels output <owner>/<slug>/<version>` (a `-v` flag does not exist in kaggle 2.2.4).
Downloads are in scratch/s6_11/ (gm_v1..gm_v8, gm_latest, as_v1..as_v5, as_latest, zhu_latest); nothing was deleted.
Labels: data/train.csv (attrition == Yes).

## georgymamarin pairs kernel (oof.npy, 699,689 rows)
- Local copy data/pub/georgymamarin_s6e12-lb-0-83733-3-p/oof.npy: AUC 0.836395, md5 e1826e9f.
- Kernel versions 1 to 8 and the current version (slug s6e12-lb-0-83863-16-model-stack-oof-shared): AUC 0.836395, md5 e1826e9f, max abs diff 0.0 for all nine.
- Folder the local harness used for the mounted copy (scratch/v11test/pub/notebooks/georgymamarin) is a symlink to the local copy, so it is the same file.

## asteriospanoras kernel (oof_lgb / oof_linear / oof_tebin)
- Local copy data/pub/asteriospanoras_s6e12-starter-eda-ba/: AUC 0.835327 / 0.831048 / 0.824873, md5 2c0d22c8 / c61aa275 / e5064dd2.
- Kernel versions 1 to 5 and the current version: identical AUC and md5, max abs diff 0.0 for every file.

## Datasets
Kaggle file sizes of the ten mounted datasets match the local data/pub copies (checked najiama, noir1112, georgymamarin 55 models, dhananjayk2609).
zhurunda/s6e12-attrition-oof-bank was re-created on 2026-12-13 05:57Z; the fresh download (scratch/s6_11/zhu_latest) has the same oof_predictions.parquet md5 (94a90d5a) as the local copy.
I did not hash every file of every dataset.

## Rerun of section 6 with the files Kaggle mounts
- Harness: scratch/s6_11/sec6_kagglemembers.ipynb (copy of scratch/v11test/sec6.ipynb) with V3_OUT = scratch/v11kaggle (the section 4 members the Kaggle run produced), pub = scratch/v11test/pub; log logs/s6_11_2026-12-13.log, 0.8 min, OK.
- Section 4 stack: 0.836834 (Kaggle run 0.836834; local v3 members 0.836827).
- Section 6 outer CV: 0.837576, 111/111 members.
- Kaggle v11: 0.837568. Local v11test (local v3 members): 0.837580.
- Reading: of the 0.000012 gap, 0.000004 comes from the section 4 members (Kaggle CPU run vs the 2026-12-01 local run). The remaining 0.000008 is not in the input files; HYPOTHESIS: BLAS / lbfgs numerics on the Kaggle image. Not tested.
- Correction to the S6-10 hypothesis: the mounted old-slug folders hold the same oof.npy as our local copy.

## Swap that reaches 0.837680
None. Both sources have one distinct OOF file each across all versions, so there is nothing to swap.
No kernel pushed, nothing submitted, no Kaggle CPU session used.
