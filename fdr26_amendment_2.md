# Second amendment to the FDR26 protocol

Written on 30 December 2026, after the search for repeated photographs and before any score of FDR26 was compared with a grade. The rules H1 and H2 and the model do not change.

## What was found

1. **Shared photographs.** 41 suspect pairs with the five other datasets. All were looked at and none shows the same eye. The pairs correlate because of the edge of the frame, mostly with one EyePACS photograph that is entirely white.
2. **Repeated photographs.** 106 pairs inside FDR26 have a correlation above 0.8. In 58, at least 25 local details also agree. The other 48 were looked at: two show the same eye, 46 show different eyes with a blurred image and the same frame.
3. **Patient identifiers.** 343 pairs of photographs share at least 25 local details, so probably an eye, but carry different patient identifiers.

## What this changes

- A pair counts as a repeated photograph only if its correlation is above 0.8 and 25 details agree, or if the same eye was confirmed by looking. The rule of the protocol then applies: 52 photographs are removed because one of each group is kept (grades agree), and 16 because grades differ. 1,143 photographs remain, 598 of grade 3 and 545 of grade 4.
- Identifiers linked by a shared eye are resampled together: 853 identifiers become 694 groups. The largest group (27 photographs) joins several persons by a chain of links, which should make the intervals more careful, not less. The estimates themselves do not depend on this.

`fdr26_test_v3.py` differs from `fdr26_test_v2.py` only by reading these groups. The lists were made by `fdr26_pairs_check.py` and `fdr26_exclude.py`.

SHA-256 of `fdr26_test_v3.py`: 4f596ea27eb6b000e57513e0737abeba31f9662c0efb2a86ac5468b665f7ce43
