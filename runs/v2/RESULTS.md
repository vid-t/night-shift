# Night Shift v2: the tables

Written by `runs/v2/tables.py` from `results.json`. Do not edit by hand. The README explains every term.

## Training

| What | Count |
|---|---|
| Training runs finished | 31 of 31 |
| Training updates | 429,816 |
| Encoder health checks passed | 1,850 of 1,850 |
| Lowest separation measured | 0.537 (warning below 0.30) |
| Runs restarted | 0 |
| Files matching the hashes frozen before the historical test | 48 |

## Held-out recordings

110 attacks in seven recordings; 6,384 scored loop windows, 137 of them attacked. A random ranking scores about 0.02.

| Method | Trained on | Average precision | Night Shift minus it (95% range) | Recordings Night Shift won | Reading |
|---|---|---|---|---|---|
| Night Shift, three runs averaged | the 3,850-row sample | 0.635 |  |  |  |
| Gradient boosting | the same rows | 0.566 | +0.070 (−0.014 to +0.140) | 6 of 7 | no clear difference |
| MiniRocket | the same rows | 0.617 | +0.019 (−0.060 to +0.091) | 5 of 7 | no clear difference |
| Gradient boosting | all training rows | 0.646 | −0.010 (−0.083 to +0.069) | 3 of 7 | no clear difference |
| MiniRocket | all training rows | 0.692 | −0.057 (−0.133 to +0.018) | 3 of 7 | no clear difference |
| Gradient boosting, computed features only | the same rows | 0.533 | +0.102 (+0.034 to +0.178) | 6 of 7 | Night Shift leads |

| Night Shift, one run alone | Average precision |
|---|---|
| Run 1 | 0.609 |
| Run 2 | 0.560 |
| Run 3 | 0.587 |
| Run 1 trained without the computed features | 0.452 |

Taking the computed features away from run 1 changes its score by −0.158 (−0.226 to −0.098). The three runs differ by 0.127 on an average recording.

| Recording | Attacks | Night Shift | Gradient boosting, same rows | MiniRocket, same rows | Gradient boosting, all rows | MiniRocket, all rows | Gradient boosting, features only |
|---|---|---|---|---|---|---|---|
| 20.07/test1 | 28 | 0.662 | 0.496 | 0.621 | 0.678 | 0.654 | 0.510 |
| 21.03/test1 | 5 | 0.639 | 0.925 | 0.967 | 0.967 | 1.000 | 0.927 |
| 21.03/test2 | 17 | 0.907 | 0.875 | 0.803 | 0.924 | 0.868 | 0.706 |
| 21.03/test3 | 8 | 0.922 | 0.854 | 0.788 | 0.781 | 0.788 | 0.790 |
| 22.04/test1 | 6 | 0.539 | 0.434 | 0.415 | 0.638 | 0.639 | 0.443 |
| 22.04/test2 | 16 | 0.646 | 0.611 | 0.599 | 0.618 | 0.775 | 0.635 |
| 23.05/hai-test2 | 30 | 0.393 | 0.321 | 0.453 | 0.384 | 0.517 | 0.285 |

### Real curves against swapped curves

| Recording | Real curves | Curves from other windows, text unchanged |
|---|---|---|
| 20.07/test1 | 0.662 | 0.102 |
| 21.03/test1 | 0.639 | 0.154 |
| 21.03/test2 | 0.907 | 0.189 |
| 21.03/test3 | 0.922 | 0.204 |
| 22.04/test1 | 0.539 | 0.058 |
| 22.04/test2 | 0.646 | 0.124 |
| 23.05/hai-test2 | 0.393 | 0.087 |
| All seven, weighted by attacks | 0.635 | 0.122 |

The drop is 0.514 (0.435 to 0.567), in 7 of 7 recordings.

## Historical test, each method at its preset cutoff

56 attacks, 82 attacked loop windows, 1,454 normal rows, 4 recordings. The cutoff of each method lets 6 of 618 normal validation rows alarm. The same rate allows 14 false alarms here.

| Method | Trained on | Attacks found (of 56) | Attacked loops found (of 82) | False alarms (limit 14) | Within the limit | Average precision |
|---|---|---|---|---|---|---|
| Night Shift, three runs averaged | the 3,850-row sample | 35 | 43 | 9 | yes | 0.749 |
| Gradient boosting | the same rows | 47 | 63 | 9 | yes | 0.867 |
| MiniRocket | the same rows | 49 | 64 | 25 | no | 0.807 |
| Gradient boosting | all training rows | 47 | 63 | 8 | yes | 0.883 |
| MiniRocket | all training rows | 52 | 72 | 18 | no | 0.886 |
| Gradient boosting, computed features only | the same rows | 38 | 44 | 15 | no | 0.677 |

| Recording | Attacks | Night Shift | Gradient boosting, same rows | MiniRocket, same rows | Gradient boosting, all rows |
|---|---|---|---|---|---|
| 20.07/test2 | 10 | 3 found, 0 false alarms | 10 found, 0 false alarms | 10 found, 5 false alarms | 10 found, 0 false alarms |
| 21.03/test5 | 12 | 9 found, 4 false alarms | 11 found, 4 false alarms | 10 found, 8 false alarms | 11 found, 3 false alarms |
| 22.04/test4 | 20 | 13 found, 3 false alarms | 15 found, 3 false alarms | 17 found, 3 false alarms | 16 found, 3 false alarms |
| 23.05/hai-test1 | 14 | 10 found, 2 false alarms | 11 found, 2 false alarms | 12 found, 9 false alarms | 10 found, 2 false alarms |

### Attack by attack

| Night Shift against | Both found | Only Night Shift | Only the other | Neither | Sign test p |
|---|---|---|---|---|---|
| Gradient boosting, same rows | 32 | 3 | 15 | 6 | 0.008 |
| MiniRocket, same rows | 31 | 4 | 18 | 3 | 0.004 |
| Gradient boosting, all rows | 30 | 5 | 17 | 4 | 0.017 |
| MiniRocket, all rows | 33 | 2 | 19 | 2 | 0.0002 |
| Gradient boosting, features only | 23 | 12 | 15 | 6 | 0.701 |

### By loop: attacked windows found

| Loop | Attacked windows | Night Shift | Gradient boosting, same rows | MiniRocket, same rows | Gradient boosting, all rows |
|---|---|---|---|---|---|
| Boiler flow (P1-FC) | 19 | 15 | 17 | 18 | 15 |
| Boiler level (P1-LC) | 14 | 6 | 12 | 14 | 12 |
| Boiler pressure (P1-PC) | 19 | 5 | 11 | 13 | 14 |
| Boiler temperature (P1-TC) | 5 | 1 | 0 | 1 | 0 |
| Turbine speed (P2-SC) | 15 | 13 | 15 | 15 | 15 |
| Water level (P3-LC) | 10 | 3 | 8 | 3 | 7 |

### Looser cutoffs

| Method | Trained on | 2% cutoff: attacks found, false alarms | 5% cutoff: attacks found, false alarms |
|---|---|---|---|
| Night Shift, three runs averaged | the 3,850-row sample | 42, 14 | 52, 53 |
| Gradient boosting | the same rows | 50, 17 | 54, 56 |
| MiniRocket | the same rows | 49, 36 | 53, 67 |
| Gradient boosting | all training rows | 51, 16 | 53, 83 |
| MiniRocket | all training rows | 52, 51 | 52, 74 |
| Gradient boosting, computed features only | the same rows | 44, 56 | 47, 109 |

### With hindsight: attacks found when the cutoff is set on the test labels

| False alarms allowed | Night Shift | Gradient boosting, same rows | MiniRocket, same rows | Gradient boosting, all rows | MiniRocket, all rows | Gradient boosting, features only |
|---|---|---|---|---|---|---|
| 0 | 11 | 21 | 0 | 23 | 16 | 24 |
| 5 | 29 | 42 | 41 | 44 | 50 | 33 |
| 9 | 35 | 49 | 43 | 47 | 51 | 36 |
| 14 | 42 | 49 | 43 | 51 | 52 | 38 |
| 20 | 45 | 51 | 48 | 52 | 52 | 41 |
| 30 | 48 | 52 | 49 | 53 | 52 | 42 |
| 40 | 52 | 54 | 49 | 53 | 52 | 43 |

Of the 21 attacks Night Shift missed, 14 had an attacked loop with a score above zero, below the cutoff. Alarming on every score above zero finds 49 attacks with 33 false alarms.

## One run at a time

Each run at its own cutoff, set the same way. Counted after the results were read.

| Run | Attacks found (of 56) | False alarms (limit 14) | Average precision |
|---|---|---|---|
| Night Shift, run 1 | 41 | 9 | 0.794 |
| Night Shift, run 2 | 27 | 8 | 0.601 |
| Night Shift, run 3 | 36 | 14 | 0.726 |
| Gradient boosting, seed 1 | 47 | 9 | 0.867 |
| Gradient boosting, seed 2 | 47 | 9 | 0.867 |
| Gradient boosting, seed 3 | 47 | 9 | 0.867 |
| XGBoost, seed 1 | 47 | 12 | 0.853 |
| XGBoost, seed 2 | 47 | 12 | 0.853 |
| XGBoost, seed 3 | 47 | 12 | 0.853 |
| XGBoost, row order 1 | 47 | 14 | 0.863 |
| XGBoost, row order 2 | 47 | 15 | 0.856 |
| XGBoost, row order 3 | 48 | 12 | 0.862 |
| MiniRocket, seed 1 | 43 | 17 | 0.717 |
| MiniRocket, seed 2 | 50 | 26 | 0.755 |
| MiniRocket, seed 3 | 45 | 14 | 0.756 |

The three Night Shift runs give the same plain answer on 1,487 of 1,536 rows. All three found 26 attacks, two found 9, one found 8, none found 13.

## Same rows, other methods

2026-12-20, after the historical test rows were scored; a third look at those recordings.

| Method | Given | Held-out average precision | Night Shift minus it (95% range) | Attacks found (of 56) | False alarms (limit 14) | Within the limit |
|---|---|---|---|---|---|---|
| Night Shift, three runs averaged | curves and computed features as text | 0.635 |  | 35 | 9 | yes |
| Gradient boosting (scikit-learn) | 39 hand-made numbers | 0.566 | +0.070 (−0.014 to +0.140) | 47 | 9 | yes |
| XGBoost, default settings | 39 hand-made numbers | 0.574 | +0.061 (−0.024 to +0.129) | 47 | 12 | yes |
| XGBoost, 300 trees at rate 0.1 | 39 hand-made numbers | 0.580 | +0.056 (−0.026 to +0.125) | 48 | 14 | yes |
| MiniRocket | raw curves | 0.617 | +0.019 (−0.060 to +0.091) | 49 | 25 | no |
| XGBoost, default settings | raw curves | 0.277 | +0.359 (+0.260 to +0.435) | 40 | 48 | no |

## Cost

| What | Estimate |
|---|---|
| The campaign of 31 runs | 3.5 hours on one rented H200, about 19 US dollars at 5.40 an hour |
| The whole day, with the failed first attempt and the diagnosis | about 49 US dollars |
| Invoice checked | no |
