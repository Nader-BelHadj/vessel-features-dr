# Amendment to the FDR26 protocol

Written on 30 December 2026, before any photograph of FDR26 was read by a program or a person. The rules H1 and H2, the exclusions, the model and the measurements do not change.

## What was found

Before reading FDR26, the preparation script checks that EyePACS photographs get their earlier maps and scores. Three runs stopped at this check:
1. it opened an archive that holds no vessel maps (programming error);
2. maps, vessel areas and discs came back, but a network score differed by 0.66 on one of eight photographs;
3. on all 1,581 EyePACS photographs, the mean score kept its order (correlation 0.998, AUROC change +0.0005) but was 0.20 higher on average, above the limit of 0.05 set in advance.

The likely cause is that the networks were saved in half precision after their scores had been computed, which changes the stored averages of the normalisation layers slightly. The full-precision networks no longer exist.

A shift of the scores changes probabilities, which H1 tests. Applying the saved networks to FDR26 with a fusion step fitted on the earlier scores would mix two versions of the same model.

## What changes

All scores now come from the same saved files: the held-out folds of the four training datasets, on which the fusion step and temperature scaling are fitted, EyePACS, and FDR26. No network is trained again and no setting changes.

Condition to go on: with these scores, the EyePACS results must stay within 0.005 of the earlier ones (AUROC 0.8100 for the network and 0.8153 with vessels; Brier score 0.2315 and 0.2095). `fdr26_test_v2.py` checks this first and stops before FDR26 if it fails.

`fdr26_test_v2.py` differs from `fdr26_test.py` only by reading these scores and by this check.

SHA-256 of `fdr26_test_v2.py`: e88db9df4426b1c25087e72d951f9bce83df35f1d5241b627b147c0ad85d8e37
