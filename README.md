# CAPat-PCG-validation

Code and outputs for the manuscript

> F. Ozturk, N. Baygin. *Segment-level versus participant-level validation of a citric acid graph pattern model for phonocardiogram classification of valvular heart disease.*

The study asks how far segment-level cross-validation estimates of a heart-sound classifier carry over to unseen participants. It uses the public BUET Multi-disease Heart Sound (BMD-HS) dataset. The classifier codes five wavelet components of each 2-s segment with a citric acid graph pattern (CAPat) and 40 statistics. Neighbourhood component analysis (NCA) and a weighted k-nearest neighbour classifier (kNN) complete the pipeline.

This repository holds the **Python reimplementation** used for all participant-grouped results. The original MATLAB code produced only the segment-fold reference results (Table 6 of the manuscript) and is not part of this repository. The reimplementation is approximate: four statistical measures, the entropy parameters, the NCA solver and the direction of edge e12 were set in this study (see the conventions below).

## Repository layout

| Path | Content |
|---|---|
| `src/prepare_data.py` | Segments the BMD-HS recordings (2 s, non-overlapping) and computes CAPat, statistical and MFCC features |
| `src/capat_lib.py` | Wavelet components, CAPat operator (edge offsets `CAPAT_PAIRS`), 40 statistical measures |
| `src/mfcc_features.py` | 52 MFCC statistics of baseline B2 |
| `src/make_jobs.py` | Fold assignments and job files of every experiment (E0, P1, P4, P5, P6, P7, seeds 2 and 3, baselines) |
| `src/capat_pipe.py` | One nested outer fit: min–max scaling, NCA weights, inner 5-fold choice of the feature count, weighted kNN |
| `src/gfeat_job.py` | CAPat features of the lag-preserving and random control graphs (P5) |
| `src/baseline_job.py` | Baselines B1 (DWT statistics + L2 logistic regression) and B2 (MFCC + RBF SVM) |
| `src/run_jobs.py`, `src/run_baselines.py` | Parallel schedulers (one processor core per fit) |
| `src/capat_analysis.py` | Score pooling, recording and participant fusion, metrics, Clopper–Pearson intervals, participant-cluster bootstrap, exact McNemar test |
| `src/reproduce_results.py` | Recomputes the reported metrics from the fit outputs |
| `src/random_graphs.json` | Edge offsets of the control graphs (`lag*`, `rnd*`; seed 2026) |
| `results/manuscript_results.json` | All metrics reported in the manuscript |
| `results/oof_scores.csv.gz` | Out-of-fold class scores of every segment in every experiment, seed and baseline, with recording, participant, label and outer fold |
| `results/fold_assignments_participant_arms.csv` | Outer fold of every participant in every participant-fold experiment and seed |
| `results/raw_fits.zip` | The 611 CAPat and 252 baseline fit outputs (`res/`, `resb/`) |
| `results/capat_edges.csv` | The 12 CAPat edges: grid coordinates, window offsets, lags, block, bit weight |
| `results/capat_worked_example_features.csv` | All 2,120 features of one public segment (`AR_016_sit_Aor`, first 8,000 samples) |

## Requirements

Python 3.11 with the packages in `requirements.txt` (tested with NumPy 2.4.6, SciPy 1.17.1, pandas 2.3.3, scikit-learn 1.9.1, PyWavelets 1.8.0). Install with

```
pip install -r requirements.txt
```

## Quick check: recompute the reported metrics without refitting

```
cd src
python prepare_data.py --download          # or: --bmdhs-dir PATH_TO_LOCAL_CLONE
python make_jobs.py                        # writes jobs/ with the exact folds of the manuscript
python -c "import zipfile; zipfile.ZipFile('../results/raw_fits.zip').extractall('.')"
python reproduce_results.py --boot 0       # point estimates; --boot 1000 gives the bootstrap intervals
```

`prepare_data.py` needs the BMD-HS files (`train.csv`, `additional_metadata.csv`, `train/*.wav`) from https://github.com/sani002/BMD-HS-Dataset. Feature extraction takes about 2.5 min on one core (`--workers N` uses N processes).

## Full rerun of all fits

```
cd src
python prepare_data.py --download --workers 8
python make_jobs.py
python run_jobs.py 8 joblist_graphs.txt    # control-graph features for P5
python run_jobs.py 8 joblist_capat.txt     # 611 nested outer fits
python run_baselines.py 8                  # 252 baseline fits
python reproduce_results.py --boot 1000
```

The 611 CAPat fits took about 5–6 h on 30 cores; the largest single fit (T1 or T3, about 7,400 training segments) takes about 18 min on one core.

## Experiments

| Code | Content |
|---|---|
| E0 | Segment folds, 10 outer × 5 inner, 109 participants as filed (agreement with the MATLAB design), T1–T3 |
| P1 | Segment folds (`P1seg`) versus participant folds (`P1part`), 7 × 5 nested CV, 108 labelled participants |
| P2 | Recording-level and participant-level fusion of the `P1part` scores (mean score, Eq. (13)) |
| P4 | Statistics only (`P4stat`), CAPat only (`P4capat`), full model (`P1part`, `P7`) |
| P5 | CAPat versus five lag-preserving and five random graphs, patients-only AS and MS tasks |
| P6 | T3 with training folds undersampled to the smallest class (`P6bal`) |
| P7 | Lesion-wise AS, AR, MR, MS present versus absent; all 108 participants or the 87 patients |
| Seeds | `_s2`, `_s3`: P1 (T1–T3), P6 and patients-only AS/MS with two further fold assignments |
| B1, B2 | Baselines on the seed-1 outer folds of P1 and of the patients-only AS/MS tasks |

Labels: the 108 labelled participants take their labels from the diagnosis columns of `train.csv`; `patient_022` (MD file prefix, mitral valve prolapse, no target-lesion labels) is used only in E0.

## Conventions of the reimplementation

- Window: 81 consecutive samples, step 1, reshaped column-wise into 9 × 9 (MATLAB `reshape`). Grid node (X, Y) maps to window offset 9(X − 1) + (9 − Y).
- Edge e compares a = W[start] with b = W[end]: SG a − b ≥ 0; UT a − b ≥ θ; LT a − b < −θ; θ = std(s, ddof = 1)/2 per component. Edge e12 is (6, 5) → (7, 3).
- Edges e1–e6 form block 1 and e7–e12 block 2; edge e of a block carries bit 2^(e − 1). Histograms hold raw window counts in the order SG, UT, LT and block 1 before block 2.
- Feature order: CAPat of x, A1, A2, A3, A4 (5 × 384), then statistics of x, A1, A2, A3, A4 (5 × 40; 20 raw then 20 absolute values).
- Statistics: max, min, mean, median, variance, std, RMS, energy, Shannon, SURE (0.2), log-energy, threshold (0.2) and norm (1.1) entropies, skewness, kurtosis, MAD, range, IQR, crest factor, mean Teager–Kaiser energy.
- NCA: σ = 1, λ = 1/n, mini-batch Adam (120 steps, 32 anchors, 768 references, learning rate 0.02); features ranked by weight; feature count chosen in inner folds from 100–500 (statistics only: 20–200) in steps of 10.
- kNN: k = 10, city-block distance on the selected min–max-scaled features, vote weight 1/(d + 10⁻¹²).
- B1: z-scored statistics, L2 logistic regression, class-balanced weights, C ∈ {0.01, 0.1, 1}; scores are class probabilities.
- B2: z-scored MFCC statistics, `SVC(kernel="rbf", gamma="scale", class_weight="balanced")`, C ∈ {0.1, 1, 10}; no probability estimates or Platt calibration; one-versus-rest-shaped decision values passed through a softmax (binary: (−d, d)). These scores are not calibrated probabilities.
- Standardization and NCA are refitted on every inner and outer training set; C and the feature count are chosen by inner folds of the same unit as the outer folds.

## Data

BMD-HS is described in S.N. Ali and colleagues, Computer Methods and Programs in Biomedicine Update 9 (2026) 100237, https://doi.org/10.1016/j.cmpbup.2026.100237, and is distributed at https://github.com/sani002/BMD-HS-Dataset under its own terms. This repository does not redistribute the recordings.

## Citation

Please cite the manuscript (see `CITATION.cff`) and the BMD-HS dataset paper.

## Licence

Code: MIT licence (see `LICENSE`). Result files: CC BY 4.0.
