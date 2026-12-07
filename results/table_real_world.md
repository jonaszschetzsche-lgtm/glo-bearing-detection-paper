# Outer-race fault, incident 1: early H1 (headline)

Days relative to the first record. H0: days 211 - 625 (239 records). H1: days 60 - 91 (26 records). Transition days 35 - 59 excluded. 95 % CIs / paired p-values: stratified block bootstrap over 7-day blocks (2000 resamples).

| method | AUC [95% CI] | P_D@0.01 [95% CI] | P_D@0.1 [95% CI] | P_D@0.01 / 0.1 off-band (label-free) | first sustained detection (day; 4 of 5, off-band 0.01) | transition: detections @0.01 (H0 thr.) |
|---|---|---|---|---|---|---|
| GLO pulse train (prop.) | 0.917 [0.84, 0.99] | 0.50 [0.27, 0.82] | 0.77 [0.54, 0.96] | 0.50 / 0.77 | 77 | 2 / 24 |
| GLO multiharmonic (prop.) | 0.916 [0.81, 0.99] | 0.46 [0.27, 0.78] | 0.85 [0.63, 1.00] | 0.65 / 0.85 | 61 | 2 / 24 |
| RCC (band sum) | 0.620 [0.52, 0.74] | 0.00 [0.00, 0.00] | 0.04 [0.00, 0.25] | 0.00 / 0.12 | never | 0 / 24 |
| ICS2 (band max.) | 0.761 [0.68, 0.86] | 0.04 [0.00, 0.09] | 0.19 [0.00, 0.78] | 0.00 / 0.19 | never | 1 / 24 |
| LCgram | 0.870 [0.79, 0.93] | 0.35 [0.12, 0.57] | 0.65 [0.44, 0.82] | 0.42 / 0.65 | 70 | 0 / 24 |
| PESOgram | 0.751 [0.68, 0.85] | 0.27 [0.00, 0.43] | 0.58 [0.38, 0.78] | 0.23 / 0.58 | 99 | 2 / 24 |

Paired differences GLO pulse train (prop.) minus reference (95 % CI; one-sided bootstrap p for 'reference >= proposed'):

| reference | dAUC | p | dP_D@0.01 | p | dP_D@0.1 | p |
|---|---|---|---|---|---|---|
| RCC (band sum) | +0.297 [0.22, 0.39] | 0.000 | +0.500 [0.27, 0.82] | 0.000 | +0.731 [0.48, 0.92] | 0.000 |
| ICS2 (band max.) | +0.156 [0.08, 0.26] | 0.000 | +0.462 [0.22, 0.82] | 0.001 | +0.577 [0.05, 0.86] | 0.013 |
| LCgram | +0.047 [-0.02, 0.15] | 0.084 | +0.154 [-0.08, 0.52] | 0.120 | +0.115 [-0.13, 0.43] | 0.217 |
| PESOgram | +0.166 [0.09, 0.23] | 0.000 | +0.231 [0.08, 0.59] | 0.013 | +0.192 [0.05, 0.29] | 0.009 |

# Outer-race fault, incident 1: H1 (all)

Days relative to the first record. H0: days 211 - 625 (239 records). H1: days 60 - 147 (67 records). Transition days 35 - 59 excluded. 95 % CIs / paired p-values: stratified block bootstrap over 7-day blocks (2000 resamples).

| method | AUC [95% CI] | P_D@0.01 [95% CI] | P_D@0.1 [95% CI] | P_D@0.01 / 0.1 off-band (label-free) | first sustained detection (day; 4 of 5, off-band 0.01) | transition: detections @0.01 (H0 thr.) |
|---|---|---|---|---|---|---|
| GLO pulse train (prop.) | 0.966 [0.92, 1.00] | 0.78 [0.60, 0.94] | 0.91 [0.77, 1.00] | 0.78 / 0.91 | 77 | 2 / 24 |
| GLO multiharmonic (prop.) | 0.965 [0.92, 1.00] | 0.76 [0.58, 0.93] | 0.93 [0.82, 1.00] | 0.84 / 0.94 | 61 | 2 / 24 |
| RCC (band sum) | 0.645 [0.56, 0.74] | 0.04 [0.00, 0.13] | 0.13 [0.06, 0.29] | 0.09 / 0.16 | never | 0 / 24 |
| ICS2 (band max.) | 0.772 [0.69, 0.85] | 0.07 [0.02, 0.16] | 0.28 [0.14, 0.65] | 0.03 / 0.28 | never | 1 / 24 |
| LCgram | 0.943 [0.90, 0.98] | 0.72 [0.49, 0.88] | 0.85 [0.73, 0.95] | 0.76 / 0.85 | 70 | 0 / 24 |
| PESOgram | 0.881 [0.80, 0.95] | 0.55 [0.31, 0.75] | 0.79 [0.64, 0.92] | 0.49 / 0.82 | 99 | 2 / 24 |

Paired differences GLO pulse train (prop.) minus reference (95 % CI; one-sided bootstrap p for 'reference >= proposed'):

| reference | dAUC | p | dP_D@0.01 | p | dP_D@0.1 | p |
|---|---|---|---|---|---|---|
| RCC (band sum) | +0.321 [0.24, 0.40] | 0.000 | +0.731 [0.57, 0.89] | 0.000 | +0.776 [0.61, 0.88] | 0.000 |
| ICS2 (band max.) | +0.194 [0.12, 0.27] | 0.000 | +0.701 [0.52, 0.87] | 0.000 | +0.627 [0.26, 0.79] | 0.000 |
| LCgram | +0.023 [-0.01, 0.06] | 0.070 | +0.060 [-0.05, 0.26] | 0.165 | +0.060 [-0.05, 0.17] | 0.179 |
| PESOgram | +0.085 [0.04, 0.14] | 0.000 | +0.224 [0.07, 0.47] | 0.004 | +0.119 [0.03, 0.20] | 0.002 |

## Calibration of the label-free off-band thresholds
In-band exceedance rate of the 239 H0 records (should be close to the nominal P_FA):

| method | nominal 0.01 | nominal 0.05 | nominal 0.1 |
|---|---|---|---|
| GLO pulse train (prop.) | 0.013 | 0.067 | 0.121 |
| GLO multiharmonic (prop.) | 0.025 | 0.096 | 0.146 |
| RCC (band sum) | 0.025 | 0.067 | 0.117 |
| ICS2 (band max.) | 0.000 | 0.054 | 0.100 |
| LCgram | 0.029 | 0.113 | 0.180 |
| PESOgram | 0.008 | 0.063 | 0.197 |

## Alarm rule on H0 (>= 3 of the last 5 consecutive H0 records above the P_FA = 0.01 threshold)

| method | H0 records with the alarm condition | alarm episodes | first H0 alarm (day) |
|---|---|---|---|
| GLO pulse train (prop.) | 0 / 239 | 0 | never |
| GLO multiharmonic (prop.) | 0 / 239 | 0 | never |
| RCC (band sum) | 0 / 239 | 0 | never |
| ICS2 (band max.) | 0 / 239 | 0 | never |
| LCgram | 0 / 239 | 0 | never |
| PESOgram | 0 / 239 | 0 | never |

## Robustness: every record cropped to the same duration (statistics_T26.npz)
H0 239 records; transition 24, early H1 26, late H1 41, H1 67 records.

| method | transition: AUC / P_D@0.01 | early H1: AUC / P_D@0.01 | late H1: AUC / P_D@0.01 | H1: AUC / P_D@0.01 |
|---|---|---|---|---|
| GLO pulse train (prop.) | 0.487 / 0.00 | 0.725 / 0.08 | 0.821 / 0.32 | 0.784 / 0.22 |
| GLO multiharmonic (prop.) | 0.487 / 0.04 | 0.743 / 0.04 | 0.801 / 0.27 | 0.779 / 0.18 |
| RCC (band sum) | 0.535 / 0.00 | 0.572 / 0.04 | 0.605 / 0.12 | 0.592 / 0.09 |
| ICS2 (band max.) | 0.481 / 0.00 | 0.597 / 0.04 | 0.609 / 0.17 | 0.604 / 0.12 |
| LCgram | 0.479 / 0.00 | 0.737 / 0.15 | 0.792 / 0.17 | 0.771 / 0.16 |
| PESOgram | 0.457 / 0.00 | 0.688 / 0.04 | 0.713 / 0.32 | 0.703 / 0.21 |

## Robustness: every record cropped to the same duration (statistics_T52.npz)
H0 239 records; transition 24, early H1 26, late H1 41, H1 67 records.

| method | transition: AUC / P_D@0.01 | early H1: AUC / P_D@0.01 | late H1: AUC / P_D@0.01 | H1: AUC / P_D@0.01 |
|---|---|---|---|---|
| GLO pulse train (prop.) | 0.633 / 0.08 | 0.790 / 0.19 | 0.959 / 0.71 | 0.893 / 0.51 |
| GLO multiharmonic (prop.) | 0.586 / 0.08 | 0.775 / 0.23 | 0.932 / 0.71 | 0.871 / 0.52 |
| RCC (band sum) | 0.636 / 0.00 | 0.555 / 0.00 | 0.613 / 0.02 | 0.591 / 0.01 |
| ICS2 (band max.) | 0.564 / 0.04 | 0.552 / 0.04 | 0.600 / 0.05 | 0.582 / 0.04 |
| LCgram | 0.606 / 0.00 | 0.816 / 0.08 | 0.958 / 0.63 | 0.903 / 0.42 |
| PESOgram | 0.524 / 0.08 | 0.673 / 0.19 | 0.894 / 0.59 | 0.808 / 0.43 |
