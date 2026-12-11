### A. Main results: one exemplar per class, drawn on the same image

IoU >= 0.5, PASCAL VOC matching, 'difficult' slivers ignored. ms here was measured while other evaluation sections competed for the CPU: use F_speed.md (tools/benchmark.py) for timing. market_stall and crates have no GT (40-70 objects): judged visually.

| image                    | class   | GT   | pred        | TP   | FP   | FN   | confused   | P    | R    | F1   | mIoU   |     ms |
|:-------------------------|:--------|:-----|:------------|:-----|:-----|:-----|:-----------|:-----|:-----|:-----|:-------|-------:|
| main                     | apple   | 5    | 5           | 5    | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.81   |        |
| main                     | orange  | 5    | 5           | 5    | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.83   |        |
| main                     | all     | 10   | 10          | 10   | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.82   |  47.58 |
| rows_dark_apples         | apple   | 6    | 4           | 3    | 1    | 3    | 0          | 0.75 | 0.50 | 0.60 | 0.66   |        |
| rows_dark_apples         | orange  | 6    | 4           | 2    | 2    | 4    | 0          | 0.50 | 0.33 | 0.40 | 0.71   |        |
| rows_dark_apples         | all     | 12   | 8           | 5    | 3    | 7    | 0          | 0.62 | 0.42 | 0.50 | 0.68   |  33.44 |
| basket_sunlight          | apple   | 3    | 16          | 2    | 14   | 1    | 0          | 0.12 | 0.67 | 0.21 | 0.60   |        |
| basket_sunlight          | orange  | 5    | 6           | 2    | 4    | 3    | 1          | 0.33 | 0.40 | 0.36 | 0.81   |        |
| basket_sunlight          | all     | 8    | 22          | 4    | 18   | 4    | 1          | 0.18 | 0.50 | 0.27 | 0.71   | 210.21 |
| exemplar_pair            | apple   | 1    | 1           | 1    | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.82   |        |
| exemplar_pair            | orange  | 1    | 1           | 1    | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.90   |        |
| exemplar_pair            | all     | 2    | 2           | 2    | 0    | 0    | 0          | 1.00 | 1.00 | 1.00 | 0.86   |  21.72 |
| market_stall             | (no GT) | -    | 23 a / 19 o | -    | -    | -    | -          | -    | -    | -    | -      | 522.78 |
| crates_apples_persimmons | (no GT) | -    | 12 a / 17 o | -    | -    | -    | -          | -    | -    | -    | -      | 406.96 |
| TOTAL (4 GT images)      | apple   | 15   | 26          | 11   | 15   | 4    | 0          | 0.42 | 0.73 | 0.54 | 0.73   |        |
| TOTAL (4 GT images)      | orange  | 17   | 16          | 10   | 6    | 7    | 1          | 0.62 | 0.59 | 0.61 | 0.81   |        |
| TOTAL (4 GT images)      | all     | 32   | 42          | 21   | 21   | 11   | 1          | 0.50 | 0.66 | 0.57 | 0.77   |        |
