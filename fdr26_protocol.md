# Protocol: do vessel measurements make the probabilities of a deep network more reliable at a new hospital? One test on FDR26

Written on 30 December 2026, before any image or any grade of a photograph of FDR26 was opened. The date of the commit is the public record.

## Why this test

On five public datasets, vessel measurements did not clearly improve how a deep network orders severe (grade 3) and proliferative (grade 4) diabetic retinopathy (AUROC). They did lower the error of its probabilities (Brier score): 0.177 to 0.163 on average over four datasets held out in turn, and 0.231 to 0.210 on EyePACS. This was noticed in finished results, so those datasets cannot confirm it. It was worse on one dataset, APTOS 2019 (0.194 to 0.208).

## Data

FDR26 (Mohammed VI University Hospital, Oujda, Morocco), version 3, https://doi.org/10.5281/zenodo.23101200. From its article we know that it holds 632 photographs of grade 3 (severe) and 579 of grade 4 (proliferative), graded on the ALFEDIAM scale, with an identifier for each patient. All photographs of these two grades are used. We have also read the abstract of another study that graded FDR26 with other networks.

Excluded, before any score is compared with a grade:
1. photographs also found in APTOS 2019, Messidor-2, IDRiD, DDR or EyePACS (search described in the supplement of the article, S10);
2. repeated photographs inside FDR26: one is kept if the grades agree, none if they differ;
3. files that cannot be read, or in which no retina is found.

No photograph is excluded for its quality.

## Model

Nothing is trained, chosen or adjusted on FDR26. The model is the one already applied to EyePACS: the mean score of three EfficientNet-B4 networks trained on APTOS 2019, Messidor-2, IDRiD and DDR, joined with 32 vessel measurements by one logistic regression fitted on out-of-fold scores of the same four datasets. Vessel maps come from VascX (May 2026).

## Rules

H1 (primary). The Brier score with vessel measurements must be
- lower than that of the network alone by at least 0.005, with p < 0.05,
- lower than that of the network after temperature scaling, with p < 0.05,
- lower than that with vessel measurements of other eyes (20 shuffles), with p < 0.05.

All three are required, so no correction for several tests is needed.

H2 (secondary). The AUROC with vessel measurements must exceed that of the network alone by at least 0.01, with p < 0.05. This repeats the rule already missed on EyePACS (0.005).

Two-sided p values and 95% intervals come from 2,000 bootstrap resamples of patients.

Description only: log-loss, difference between mean probability and observed frequency, isotonic regression, correction of the grade mix by expectation-maximisation, topology, results by camera if the files allow it.

## What will be reported

The result will be reported whatever it is, with the output of `fdr26_test.py`, which was written and tested on made-up data before this protocol was published. If H1 is not met, the article will say that the gain in reliability was not confirmed.

SHA-256 of `fdr26_test.py`: 53e8ca64aba74bd4a8eb03de2799a567fc38aaeaebda4e8bc2eca5598093eba1
