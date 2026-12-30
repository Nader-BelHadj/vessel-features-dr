# Protocol: a fusion that learns how far to trust the network from datasets that the network has never seen. One test on the Paraguay dataset

Written on 30 December 2026, before the archive of the dataset was downloaded or opened. The date of the commit is the public record.

## Why this test

On FDR26, vessel measurements lowered the errors of the network, but both versions stayed worse than a constant prediction. The usual fusion learns its weights inside datasets that the networks know, where the network looks better than it is elsewhere. It then trusts the network too much at a new hospital.

The new fusion learns its weights on whole datasets that the networks scoring them had never seen. Tried afterwards on known datasets (`fusion_unseen_datasets.py`), it lowered the Brier score of the network with vessel measurements from 0.209 to 0.193 on EyePACS and from 0.324 to 0.300 (four datasets) or 0.286 (five) on FDR26. It was worse on APTOS 2019. These results suggested the method and cannot confirm it.

## Data

Dataset from fundus images for the study of diabetic retinopathy, version 3 (Hospital de Clinicas, Universidad Nacional de Asuncion, Paraguay), https://doi.org/10.5281/zenodo.4891308. Only its web page has been read. It gives 210 severe and 139 very severe non-proliferative photographs (here grade 3), 116 proliferative and 145 advanced proliferative (here grade 4), one camera, and no patient identifier.

Excluded before any score is compared with a grade: photographs also found in the six datasets already used; repeated photographs (correlation above 0.8 and 25 agreeing details, or confirmed by looking): one is kept if the grades agree, none if they differ; unreadable files. Photographs that share an eye are resampled together. No photograph is excluded for its quality.

## Models

Nothing is trained or fitted on this dataset, and no network is trained again. The three networks are those applied to EyePACS and FDR26, from the same saved files.

- Usual network: logistic regression on the score of the network, fitted on out-of-fold scores of the four development datasets.
- Usual fusion: the same with 32 vessel measurements.
- New fusion: logistic regression on the score and 32 vessel measurements, fitted on six datasets (APTOS 2019, Messidor-2, IDRiD, DDR, EyePACS, FDR26), each scored by networks that never saw it. Datasets have equal weight, and the penalty is chosen with whole datasets as folds.

## Rules, tested in this order; each needs the one before

1. H1 (primary). The Brier score of the new fusion with vessels is lower than that of the usual network by at least 0.005 with p < 0.05, and lower than that of a constant prediction equal to the true share of grade 4, with p < 0.05.
2. H2. It is lower than that of the usual fusion with vessels, p < 0.05.
3. H3. It is lower than that of the new fusion without vessels and than that with vessels of other eyes (20 shuffles), both p < 0.05.

Secondary: AUROC at least 0.01 higher than that of the usual network, p < 0.05.

Two-sided p values and 95% intervals come from 2,000 bootstrap resamples.

## What will be reported

The result will be reported whatever it is. If H1 is not met, the article will say that the new fusion was not confirmed.

SHA-256 of `paraguay_test.py`: 1415cfa60b8560aa2662116663caedfaff6007f358062b947c99698cc52cfd13
