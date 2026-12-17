# Fixed low-pass downsampling under patient-level evaluation on BreaKHis

Code, split manifests, audits and per-run outputs for the revised manuscript

> R. Onjun, T. Sritarapipat, S. Kaennakham. *Symlet Wavelet Pooling for Breast Histopathology Classification Under Patient-Level Evaluation: Effects of Gain, Filter Shape and Backbone*. Journal of Data Science and Intelligent Systems (submitted, manuscript JDSIS-12523, revision 1).

Repository: https://github.com/bhptsut/breakhis-patient-level-lowpass · Release: v1.0-jdsis12523-r1 · Archived copy: [![DOI](https://zenodo.org/badge/DOI/10.5281/zenodo.25340649.svg)](https://doi.org/10.5281/zenodo.25340649)

The study compares downsampling operators (max, average, strided convolution, Symlet2 kernel K and K/2, Symlet2 K/2 with symmetric padding, binomial BlurPool) in a CNN trained from scratch and in an ImageNet-pretrained DenseNet121. It uses eight-subtype classification of BreaKHis 40× images under patient-grouped five-fold cross-validation. Every number in Tables 3–5 and Figures 1, 2 and 4–7 can be regenerated from the files in this repository with one command (see [Reproduce the tables and figures](#reproduce-the-tables-and-figures)).

## Repository layout

```
notebooks/                          Google Colab notebooks, in the order they were run
  01_patient_split_duplicate_audit  archive checksum, patient IDs from file names, full duplicate audit, DWT–IDWT check, first split
  02_fold_fix_old_folder_trace      split v2; traces every file of the previous (image-level) folders back to the archive
  03_class_audit_split_v3           per-class audit; final split v3 (used for all reported runs)
  04_training_core_20runs           max, avg, Symlet2 K, Symlet2 K/2 × 5 folds (CNN, 150 epochs)
  05_training_baselines_30runs      Symlet2 K/2 symmetric padding, BlurPool, strided conv, DenseNet121 × 3 variants × 5 folds
data/manifest/                      split used in the paper (v3)
  manifest_40X_patient_folds_v3.csv one row per image: file, patient_id, subtype, class_index, MD5s, archive path, role in folds 0–4
  split_config_v3.json              split rule, fold seed (2864), class order, excluded identifier (14-13412)
  fold_coverage_*_v3.csv            patients and images per subtype and role in each fold (Table 2)
  counts_per_subtype.csv            patients and images per subtype, before and after exclusion
  archive_md5.txt                   MD5 of BreaKHis_v1.tar.gz used (2ffacd09df4a038d644fa6c96aef0ff5)
  superseded/                       split versions v1 and v2, kept for transparency (not used for results)
data/audit/
  duplicate_audit_pairs.csv         all 125 duplicate pairs in the archive (file, pixel and near-duplicate search)
  dwt_idwt_summary.csv, dwt_idwt_pixel_difference.csv   DWT–IDWT round trip on all 1,931 images (Reviewer B, Comment 6)
  old_folder_trace.csv, old_folder_per_class_audit.csv  provenance of every file in the previous image-level folders
runs/<config>_fold<k>/              50 runs (10 configurations × 5 folds)
  test_predictions.csv              per-image class probabilities and prediction, final-epoch and best-validation checkpoints
  history.csv                       per-epoch loss, accuracy, validation loss and accuracy, learning rate, epoch time
  done.json                         settings, seed, class weights, patient counts, parameters, MACs, timing, environment
analysis/
  reproduce_results.py              all tables and Figures 1, 4–7 from runs/
  figure2_schematic.py              Figure 2
results/                            output of the two scripts (tables/*.csv, figures/*.png), committed for reference
environment/                        package versions of the audit notebooks and of the training runs
```

Configuration names: `max`, `avg`, `sym2_K` (Symlet2 kernel K, gain 2), `sym2_K2` (K/2, gain 1, zero padding), `sym2_K2_sym` (K/2, symmetric padding), `blur4` (binomial [1,3,3,1], gain 1), `sconv` (learnable 3×3 stride-2 convolution), `dn_avg`, `dn_sym2_K2`, `dn_blur4` (DenseNet121 with the transition-layer pooling as given).

Class order everywhere (`class_index` 0–7): adenosis, ductal carcinoma, fibroadenoma, lobular carcinoma, mucinous carcinoma, papillary carcinoma, phyllodes tumour, tubular adenoma.

## Data

BreaKHis is not redistributed here. Download `BreaKHis_v1.tar.gz` from the dataset's page at the Federal University of Paraná (https://web.inf.ufpr.br/vri/databases/breast-cancer-histopathological-database-breakhis/) and cite Spanhol et al. (2016), *IEEE Trans. Biomed. Eng.* 63(7):1455–1462, https://doi.org/10.1109/TBME.2015.2496264. Check the archive against `data/manifest/archive_md5.txt`; the `relpath` column of the manifest gives each image's path inside the archive, and `file_md5` lets you confirm every file.

The analysis uses the 40× images. Identifier 14-13412 appears under both ductal and lobular carcinoma with 123 pixel-identical cross-label pairs, so it is excluded, leaving 1,931 images from 80 patient identifiers.

## Reproduce the tables and figures

Needs Python ≥ 3.9 and the packages in `requirements-analysis.txt`; no GPU, no dataset.

```bash
pip install -r requirements-analysis.txt
python analysis/reproduce_results.py
python analysis/figure2_schematic.py
```

This rewrites `results/`. The tables match the manuscript exactly; the figures can differ from the published ones in fonts only. The patient-cluster bootstrap uses 5,000 resamples of patients within each subtype with seed 12523, the same resamples for every configuration.

| Output | Manuscript |
|---|---|
| `results/tables/pooled_oof_metrics.csv`, `pooled_oof_bootstrap_ci.csv`, `cost_and_training.csv` | Table 3, Figure 4, Section 4.5 |
| `results/tables/paired_differences.csv` | Table 4 |
| `results/tables/per_class_metrics.csv` | Table 5, Section 4.4 |
| `results/tables/per_fold_metrics.csv` | per-fold results and Wilcoxon tests (descriptive) |
| `results/figures/Figure1_…`, `Figure2_…`, `Figure4_…` to `Figure7_…` | Figures 1, 2, 4–7 |

Figure 3 shows example BreaKHis images. It is not included because the images are not redistributed here.

## Re-run the experiments

The notebooks were run on Google Colab with Google Drive mounted. Each one sets its input and output folders near the top (`/content/drive/MyDrive/...`); change these to your own paths.

1. Notebooks 01–03 need the extracted archive and no GPU. Notebook 03 writes the v3 manifest used by the training notebooks. Notebooks 01–02 also audit the previous image-level folders, which are not part of this release; skip those cells.
2. Notebooks 04 and 05 train one run per (configuration, fold). They skip any run whose `done.json` already exists, so a session can be resumed. All 50 reported runs used one NVIDIA L4 GPU with TensorFlow deterministic operations enabled (about 12.5 GPU hours in total).

Training environment (from `environment/training_environment.json`): Python 3.13.18, TensorFlow 2.21.0, Keras 3.15.1, NumPy 2.4.6, PyWavelets 1.8.0; see `requirements-training.txt`. Seeds: model initialisation `12523 + fold`; image order and augmentation from NumPy generators seeded by (12523, fold, epoch), so within a fold every configuration sees the same initial weights, image order and augmentations.

Exact bitwise reproduction is expected only with the same GPU type, driver and package versions. Model weights are not included because of their size: two checkpoints per run (final epoch and best validation loss), each about 100 MB for the CNN and 28 MB for DenseNet121. They are available from the authors on request.

## Withdrawn image-level results

The results of the original submission came from an image-level split in which test patients also appeared in training. They are withdrawn and are not part of this repository. The provenance of every file in the previous image-level folders is documented in `data/audit/old_folder_trace.csv`. The original experiment register was provided to the reviewers and is available from the authors on request.

## Citation and licence

See `CITATION.cff`. Code (`analysis/`, `notebooks/`): MIT licence (`LICENSE`). Manifests, audits, run outputs and results (`data/`, `runs/`, `results/`): CC BY 4.0 (`LICENSE-DATA`). BreaKHis images remain under the dataset's own terms.

## Contact

Ratapong Onjun, School of Mathematics and Geoinformatics, Institute of Science, Suranaree University of Technology, Thailand. d6400798@g.sut.ac.th
