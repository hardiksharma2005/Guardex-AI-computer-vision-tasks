### B. Baselines vs ours (same exemplars, same working scale)

template = multi-scale normalised cross-correlation; orb = ORB keypoints + ratio test + RANSAC homography.

| case                        |   GT |   pred |   TP |   FP |   FN |   confused |    P |    R |   F1 | mIoU   |     ms |
|:----------------------------|-----:|-------:|-----:|-----:|-----:|-----------:|-----:|-----:|-----:|:-------|-------:|
| template / main             |   10 |      4 |    3 |    1 |    7 |          1 | 0.75 | 0.30 | 0.43 | 0.90   | 102.56 |
| template / rows_dark_apples |   12 |      2 |    2 |    0 |   10 |          0 | 1.00 | 0.17 | 0.29 | 0.99   |  65.78 |
| template / basket_sunlight  |    8 |      3 |    3 |    0 |    5 |          0 | 1.00 | 0.38 | 0.55 | 0.90   | 162.08 |
| template / exemplar_pair    |    2 |      2 |    2 |    0 |    0 |          0 | 1.00 | 1.00 | 1.00 | 0.99   |  41.05 |
| **template / TOTAL**        |   32 |     11 |   10 |    1 |   22 |          1 | 0.91 | 0.31 | 0.47 | 0.93   |  92.87 |
| orb / main                  |   10 |      0 |    0 |    0 |   10 |          0 | 0.00 | 0.00 | 0.00 | -      |  12.36 |
| orb / rows_dark_apples      |   12 |      0 |    0 |    0 |   12 |          0 | 0.00 | 0.00 | 0.00 | -      |   6.76 |
| orb / basket_sunlight       |    8 |      0 |    0 |    0 |    8 |          0 | 0.00 | 0.00 | 0.00 | -      |  13.58 |
| orb / exemplar_pair         |    2 |      0 |    0 |    0 |    2 |          0 | 0.00 | 0.00 | 0.00 | -      |   4.53 |
| **orb / TOTAL**             |   32 |      0 |    0 |    0 |   32 |          0 | 0.00 | 0.00 | 0.00 | -      |   9.31 |
| ours / main                 |   10 |     10 |   10 |    0 |    0 |          0 | 1.00 | 1.00 | 1.00 | 0.82   |  61.94 |
| ours / rows_dark_apples     |   12 |      8 |    5 |    3 |    7 |          0 | 0.62 | 0.42 | 0.50 | 0.68   |  34.06 |
| ours / basket_sunlight      |    8 |     22 |    4 |   18 |    4 |          1 | 0.18 | 0.50 | 0.27 | 0.71   | 216.35 |
| ours / exemplar_pair        |    2 |      2 |    2 |    0 |    0 |          0 | 1.00 | 1.00 | 1.00 | 0.86   |  21.47 |
| **ours / TOTAL**            |   32 |     42 |   21 |   21 |   11 |          1 | 0.50 | 0.66 | 0.57 | 0.77   |  83.45 |
