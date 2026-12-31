# Vessel topology and vessel measurements, severe versus proliferative diabetic retinopathy

Code of the article "Vessel measurements reduce the probability errors of a deep network at a new hospital: severe versus proliferative diabetic retinopathy".

The scripts are the ones that were run, with their original comments. Each one reads the outputs of the steps before it from `/kaggle/input` (or the folder in the variable `E4_IN`) and writes to `/kaggle/working` (or `E4_OUT`). In the comments, "hospital" means "dataset" and "density" means "vessel measurements".

| File | What it does | SHA-256, first 16 characters |
| --- | --- | --- |
| `01a_vessel_maps_four_datasets.ipynb` | Vessel and disc maps (part 1 of 3; the other parts differ only by the part number) | not given |
| `01b_vessel_maps_eyepacs.py` | The same maps for EyePACS | `0c8c07f96063c68f` |
| `01c_crops_eyepacs.py` | Retina crops for EyePACS | `1e798b69a395e82f` |
| `feat.py` | Topology (48) and vessel measurements (32) | `1f7f6a765a8b48b4` |
| `train.py` | EfficientNet-B4, one dataset held out in turn | `2223be8b2602348d` |
| `train_eyepacs.py` | EfficientNet-B4 trained on the four datasets, applied to EyePACS | `8341ae2723784815` |
| `topology_main.py` | Topology: main comparison on the four datasets | `4087b8717fe6dbbf` |
| `topology_skeleton_branch_points.py` | Topology: skeleton and branch-point topology (S2) | `a8ffb9ee7b2ea1cb` |
| `topology_earlier_method.py` | Topology: our earlier published method (S8) | `ade2e2befa014ada` |
| `rips2d.cpp` | Topology: exact persistence of points on a pixel grid, also written by the script above | `3e019d9c6abd82ad` |
| `topology_earlier_method_standardised.py` | Topology: the same with standardised topology (S8) | `381609b6b060dce8` |
| `topology_other_eyes_eyepacs.py` | Topology: topology of other eyes on EyePACS (needs `e11.py`) | `fc3437e0902a3c0e` |
| `measurements_four_datasets_quality.py` | Measurements: vessel measurements and photo quality, four datasets (S6) | `9b07ee3dcc31afe3` |
| `measurements_confirmation_eyepacs.py` | Measurements: planned confirmation on EyePACS | `655aaf1a6b3a13af` |
| `measurements_idrid_reta_overlap.py` | IDRiD photographs shared with the vessel model (S10) | `2803d363d6cc1e32` |
| `explain_loops.py` | Explanation: loop counts by grade (S3) | `0551d7eabf9ba150` |
| `explain_local_clusters.py` | Explanation: local clusters of loops (S2) | `73b36bd2f5dbd743` |
| `explain_resolution.py` | Explanation: image resolution (S4) | `26ecf6e06c39607e` |
| `explain_expert_drawings.py` | Explanation: expert drawings of abnormal vessels against the vessel maps (S13) | `0abff6aa1df8b884` |
| `e11.py` | Robustness (S9) | `84b7412e7b5a0c70` |
| `e13.py` | Fusion methods, thresholds, calibration, overlap (S11, S12; needs `e11.py`) | `02e07552a0e23250` |
| `overlap_training_photographs.py` | Search for training photographs of the vessel model in the five datasets (S10) | `d7459d81d37d3e69` |
| `overlap_results_without_shared.py` | Results without the shared IDRiD photographs (S10; needs `e11.py`, and `measurements_idrid_reta_overlap.py` renamed `e12.py`) | not given |
| `intervals_patients_photographs.py` | Intervals of EyePACS over patients and over photographs, versions of the libraries (S9, S15; needs `e11.py`) | not given |
| `folds_whole_datasets.py` | Fusion repeated with whole datasets as folds (S9; needs `e11.py`) | `c791400018acc8d4` |
| `planted_signal_usual_evaluation.py` | Check of the test itself: planted signal, and a usual evaluation (S16; needs `e11.py`) | `eddd4dfb6ffb57a4` |
| `errors_of_probabilities.py` | Errors of the probabilities on the first five datasets (S17; needs `e11.py`) | `5711fce3711ba35f` |
| `errors_against_recalibration.py` | The same against usual corrections (S17; needs `e11.py`) | `b1561f5950846ce1` |

## Test on FDR26 (30 December 2026)

The result, with every amendment, is in S17 of the supplement. The dates of the commits show what was public before the result.

| File | What it does |
| --- | --- |
| `fdr26_protocol.md` | Protocol, public before any photograph of FDR26 was read |
| `fdr26_amendment.md` | First amendment: scores computed again from the saved networks |
| `fdr26_amendment_2.md` | Second amendment: repeated photographs and linked identifiers, before any score was compared with a grade |
| `fdr26_prepare.py`, `fdr26_table.py` | Maps, crops and network scores, then `feat.py` |
| `fdr26_overlap.py`, `fdr26_pairs_check.py`, `fdr26_exclude.py` | Search for shared and repeated photographs, list of exclusions |
| `fdr26_test_v3.py` | The test, run once |
| `fdr26_test.py`, `fdr26_test_v2.py` | Earlier versions of the test, published but not run on FDR26 |
| `fdr26_look.py`, `fdr26_size.py` | Description after the test |

## Test on the Paraguayan dataset (31 December 2026)

The rule was not met: the new fusion with vessel measurements had a lower Brier score than the usual network (0.224 against 0.320), but not clearly lower than a constant prediction (0.244, p = 0.27). Everything is in S18 of the supplement.

| File | What it does |
| --- | --- |
| `paraguay_protocol.md` | Protocol, public before the archive was downloaded |
| `fusion_unseen_datasets.py` | The new fusion, tried on known datasets before the protocol |
| `paraguay_prepare.py`, `paraguay_table.py` | Maps, crops and network scores, then `feat.py` |
| `paraguay_overlap.py`, `paraguay_groups.py` | Search for shared and repeated photographs, list of exclusions |
| `paraguay_exclusions.md` | Exclusions, public before any score was compared with a grade |
| `paraguay_test.py` | The test, run once (needs `fdr26_test_v3.py`) |
| `paraguay_after.py`, `paraguay_after2.py` | Description after the test: fusion of the article, share of grade 4 estimated without grades |
| `marker_check.py` | Description after the test: role of the marker of a missing optic disc |

`vx.py` runs the VascX vessel model. `explain_resolution.py` and `explain_expert_drawings.py` need it beside them.

## Groups of photographs

The scripts group photographs by a column named `patient`, and some comments speak of patient-grouped folds. Only for EyePACS does this column hold a patient. For APTOS 2019, Messidor-2, IDRiD and DDR it holds the name of the photograph, because the copies used do not identify patients; confirmed duplicates of APTOS 2019 share one name (S9).

## Data

APTOS 2019, EyePACS, Messidor-2, IDRiD, DDR, FDR26, the Paraguayan dataset, MAPLES-DR and Refined IDRiD must be downloaded from their providers. No photograph is included here.

## Other code used

- Vessel model: VascX, https://github.com/Eyened/rtnls_vascx_models (non-commercial licence)
- Our earlier method: https://github.com/Nader-BelHadj/plosene, commit 09bff48

## Licence

MIT licence, see `LICENSE`. It covers the code of this repository only. The VascX models, our earlier method in its own repository and the photographs keep their own terms.
