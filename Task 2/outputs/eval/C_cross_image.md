### C. Cross-image: exemplars from main.jpg, applied to other photos

Colour model from main.jpg; only the object size is taken from the query photo (one-number calibration for a different camera distance).

| case             |   GT |   pred |   TP |   FP |   FN |   confused |    P |    R |   F1 |   mIoU |   F1 with own exemplars |
|:-----------------|-----:|-------:|-----:|-----:|-----:|-----------:|-----:|-----:|-----:|-------:|------------------------:|
| rows_dark_apples |   12 |      4 |    1 |    3 |   11 |          0 | 0.25 | 0.08 | 0.12 |   0.58 |                    0.50 |
| basket_sunlight  |    8 |     11 |    2 |    9 |    6 |          1 | 0.18 | 0.25 | 0.21 |   0.61 |                    0.27 |
| exemplar_pair    |    2 |      2 |    2 |    0 |    0 |          0 | 1.00 | 1.00 | 1.00 |   0.84 |                    1.00 |
