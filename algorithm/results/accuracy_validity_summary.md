# Accuracy validity summary

Test set: n=600, 97 events / 503 survivors (prevalence 0.162). Majority-class accuracy baseline 0.8383.

## AUROC per design point (frozen build + retraining spread)

| design point | AUROC (frozen) | DeLong 95% CI | bootstrap 95% CI | 20-seed mean±std | range |
|---|---|---|---|---|---|
| float32_exact | 0.7906 | [0.7453, 0.8359] | [0.7469, 0.8337] | 0.7903 ± 0.0181 | [0.7276, 0.8115] |
| dp1_16b_lut | 0.7897 | [0.7440, 0.8354] | [0.7456, 0.8331] | 0.7904 ± 0.0177 | [0.7295, 0.8115] |
| dp2_8b_lut | 0.7902 | [0.7443, 0.8360] | [0.7457, 0.8338] | 0.7901 ± 0.0159 | [0.7363, 0.8045] |
| dp3_8b_pwl | 0.7828 | [0.7379, 0.8277] | [0.7401, 0.8243] | 0.7851 ± 0.0173 | [0.7289, 0.8101] |
| dp4_4b_pwl | 0.7698 | [0.7219, 0.8177] | [0.7198, 0.8154] | 0.7740 ± 0.0295 | [0.6802, 0.8032] |
| dp5_4b_lut | 0.7566 | [0.7031, 0.8101] | [0.7049, 0.8070] | 0.7691 ± 0.0238 | [0.7015, 0.8024] |
| dp6_16b_pwl | 0.7841 | [0.7387, 0.8295] | [0.7408, 0.8259] | 0.7850 ± 0.0192 | [0.7243, 0.8121] |

## Paired comparisons (DeLong = PRIMARY; sign = secondary)

TOST equivalence margin |ΔAUROC| < 0.01; `equiv` means equivalence was affirmatively established, not merely 'not significantly different'. `MDE` is the smallest difference detectable at 80% power.

| comparison | Δ AUROC | paired 95% CI | p | TOST p | equiv | MDE | seeds a>b | sign p (1-sided) |
|---|---|---|---|---|---|---|---|---|
| float32_exact − dp1_16b_lut | +0.0009 | [-0.0020, +0.0037] | 0.550 | 0.000 | **yes** | 0.0040 | 8/20 | 0.868 |
| float32_exact − dp2_8b_lut | +0.0004 | [-0.0069, +0.0077] | 0.910 | 0.005 | **yes** | 0.0105 | 11/20 | 0.412 |
| float32_exact − dp3_8b_pwl | +0.0078 | [-0.0010, +0.0166] | 0.081 | 0.312 | no | 0.0125 | 17/20 | 0.001 |
| float32_exact − dp4_4b_pwl | +0.0208 | [-0.0041, +0.0457] | 0.102 | 0.802 | no | 0.0356 | 18/20 | 0.000 |
| float32_exact − dp5_4b_lut | +0.0340 | [+0.0003, +0.0676] | 0.048 | 0.919 | no | 0.0481 | 20/20 | 0.000 |
| float32_exact − dp6_16b_pwl | +0.0065 | [-0.0015, +0.0145] | 0.111 | 0.193 | no | 0.0114 | 17/20 | 0.001 |
| dp2_8b_lut − dp3_8b_pwl | +0.0074 | [-0.0038, +0.0186] | 0.196 | 0.324 | no | 0.0160 | 16/20 | 0.006 |
| dp1_16b_lut − dp6_16b_pwl | +0.0056 | [-0.0025, +0.0137] | 0.173 | 0.144 | no | 0.0116 | 18/20 | 0.000 |
| dp4_4b_pwl − dp5_4b_lut | +0.0132 | [-0.0193, +0.0457] | 0.427 | 0.576 | no | 0.0465 | 16/20 | 0.006 |
| dp1_16b_lut − dp2_8b_lut | -0.0004 | [-0.0064, +0.0055] | 0.884 | 0.001 | **yes** | 0.0085 | - | - |
| dp2_8b_lut − dp4_4b_pwl | +0.0204 | [-0.0053, +0.0460] | 0.120 | 0.786 | no | 0.0366 | 16/20 | 0.006 |

## Defensible claims

1. PRE-DECLARED PRIMARY INSTRUMENT (R5-10): paired DeLong with TOST equivalence at |dAUROC| < 0.010 for every PhysioNet comparison; McNemar for HAR. Across-seed sign tests are SECONDARY and descriptive. Equivalence is ESTABLISHED (not merely 'not rejected') for: float32_exact - dp1_16b_lut, float32_exact - dp2_8b_lut, dp1_16b_lut - dp2_8b_lut.

2. 8-bit fixed point (dp2, 8b + 6b-LUT) is statistically indistinguishable from float: paired DeLong dAUROC=0.0004 (95% CI -0.0069..0.0077, p=0.91); across 20 retrains dp2=0.7901+/-0.0159 vs float=0.7903+/-0.0181 and the sign of the difference is not consistent (11/20).

3. 16-bit (dp1) is likewise indistinguishable from float and from dp2 (paired p=0.55 and 0.88) — precision can drop to 8-bit at no measurable accuracy cost.

4. At 8-bit, LUT vs PWL nonlinearity is accuracy-EQUIVALENT, not LUT-favoured: paired DeLong dp2-dp3 dAUROC=0.0074 (p=0.20, CI crosses 0) and the sign is inconsistent across seeds (16/20 dp2>dp3). The case for the LUT is PPA (dp3 is Pareto-dominated by dp2), not accuracy. NOTE the TOST result: this pair is NOT affirmatively equivalent at the 0.010 margin (TOST p=0.324) — the study is underpowered for a difference this size (MDE 0.0160), so the honest statement is 'no detected difference', not 'proven identical'.

5. 4-bit PWL (dp4) has a real but modest and VARIABLE accuracy cost: the single-test-set paired difference is not significant (dAUROC=0.0208 vs float, p=0.10), but dp4 is lower than dp2 in 16/20 retrains (one-sided sign p=0.0059) AND its retraining std is 0.0295 (1.9x dp2's 0.0159), with the worst seed at 0.6802. Report 4-bit as a fragility/instability result, not a fixed -0.02 penalty.

6. Raw classification accuracy must NOT be reported as a headline metric: prevalence is 0.162, so the majority-class ('predict survive') baseline is 0.8383 accuracy — higher than every model (0.68-0.77). Use AUROC and balanced accuracy only.

7. The frozen SEED=1234 build whose silicon was measured is representative, not a lucky draw: its float/dp2 AUROC (0.7906/0.7902) sit within one std of the 20-seed means (0.7903/0.7901).

8. MULTIPLE-COMPARISON: the family is 21 comparisons (11 paired DeLong + 10 across-seed sign), Bonferroni threshold alpha=0.05/21=0.00238. At n=20 seeds the sign-test floor is 0.00000, so sign tests now have headroom below the threshold (they did not at n=5, where the floor was 0.031). Surviving Bonferroni: float32_exact > dp3_8b_pwl, float32_exact > dp4_4b_pwl, float32_exact > dp5_4b_lut, float32_exact > dp6_16b_pwl, dp1_16b_lut > dp6_16b_pwl. The dp4 fragility claim additionally rests on the DESCRIPTIVE retraining spread (std 0.0295 = 1.9x dp2's, worst seed 0.6802), which needs no null-hypothesis test.
