### Speed

CPU: Intel64 Family 6 Model 126 Stepping 5, GenuineIntel, OpenCV 5.1.0, 4 threads, 200 runs each. Single-image timings, no batching.

| image                    | photo px   | working px   | full photo ms (median / min)   | camera-res ms (median / min)   |   camera-res FPS (median) | search / decide ms (median)   |
|:-------------------------|:-----------|:-------------|:-------------------------------|:-------------------------------|--------------------------:|:------------------------------|
| main                     | 661x360    | 288x157      | 15.1 / 12.8                    | 13.8 / 11.7                    |                        72 | 10.9 / 2.1                    |
| exemplar_pair            | 1245x700   | 155x87       | 10.0 / 5.8                     | 6.1 / 3.6                      |                       165 | 4.9 / 0.9                     |
| rows_dark_apples         | 612x408    | 206x137      | 16.1 / 9.2                     | 14.1 / 8.3                     |                        71 | 11.1 / 2.9                    |
| basket_sunlight          | 2592x3456  | 213x284      | 72.9 / 55.2                    | 38.7 / 32.6                    |                        26 | 31.0 / 7.3                    |
| market_stall             | 2784x4176  | 441x662      | 181.5 / 140.5                  | 148.5 / 111.4                  |                         7 | 126.3 / 19.0                  |
| crates_apples_persimmons | 2304x3806  | 321x530      | 147.0 / 104.2                  | 127.3 / 91.0                   |                         8 | 107.4 / 18.7                  |
