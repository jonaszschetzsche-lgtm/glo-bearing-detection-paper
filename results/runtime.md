# Runtime per record (N = 262144, 104.9 s at 2500 Hz), median ± std in s

Devices: cuda:0 = NVIDIA RTX A6000; cpu = Intel(R) Xeon(R) Gold 6330N CPU @ 2.20GHz, 28 threads

| method | cuda:0 OR | cuda:0 IR | cpu OR | cpu IR |
|---|---|---|---|---|
| GLO pulse train (prop.) | 0.066 ± 0.001 | 0.264 ± 0.007 | 0.432 ± 0.045 | 2.900 ± 0.020 |
| GLO multiharmonic (prop.) | 0.014 ± 0.001 | 0.014 ± 0.000 | 0.117 ± 0.001 | 0.113 ± 0.000 |
| RCC | 0.017 ± 0.001 | 0.017 ± 0.001 | 0.211 ± 0.003 | 0.205 ± 0.012 |
| ICS2 | 0.018 ± 0.001 | 0.017 ± 0.001 | 0.206 ± 0.006 | 0.205 ± 0.008 |
| LCgram | 0.026 ± 0.001 | 0.026 ± 0.001 | 0.329 ± 0.012 | 0.349 ± 0.031 |
| PESOgram | 0.058 ± 0.004 | 0.058 ± 0.001 | 0.648 ± 0.019 | 0.619 ± 0.007 |
| GLO Stage 1 only (prewhitening + envelope) | 0.009 ± 0.001 | 0.009 ± 0.001 | 0.078 ± 0.001 | 0.074 ± 0.002 |
