# Dev leave-one-out scores (30 labelled cases), MEASURED

Score = mean of all-case and contested-case (graphene, apoferritin) macro-F1 x 100, as in the kit.

| setting | model | all | contested | final |
|---|---|---|---|---|
| kit public baseline (rules from registration) | rules | 50.0 | 52.4 | 51.2 |
| specimen only (most common origin, LOO) | - | 23.8 | 20.0 | 21.9 |
| ALL techniques + specimen prior | lr | 83.5 | 69.4 | 76.5 |
| ALL techniques, no specimen prior | lr | 80.0 | 69.4 | 74.7 |
| ALL techniques + specimen prior | rf | 61.7 | 30.4 | 46.0 |
| ALL techniques, no specimen prior | rf | 61.7 | 30.4 | 46.0 |

## Per technique (final score; all groups use the specimen prior)

| technique | only (lr) | only (rf) | all_minus (lr) | all_minus (rf) |
|---|---|---|---|---|
| cusum | 65.4 | 46.3 | 50.4 | 44.3 |
| icgn | 59.7 | 58.3 | 61.8 | 45.1 |
| zncc | 53.2 | 51.0 | 69.0 | 49.5 |
| detector | 52.2 | 41.1 | 70.0 | 58.2 |
| unet | 50.5 | 58.4 | 76.5 | 52.5 |
| drift | 49.5 | 42.8 | 72.3 | 58.2 |
| fmellin | 47.7 | 32.8 | 65.9 | 54.4 |
| poisson | 46.0 | 52.9 | 71.6 | 54.4 |
| clahe | 41.2 | 35.6 | 76.5 | 47.8 |
| piv | 41.0 | 47.3 | 76.5 | 46.0 |
| rowscan | 39.9 | 41.2 | 71.6 | 60.9 |
| kalman | 39.2 | 38.3 | 71.6 | 59.0 |
| dots | 37.4 | 41.1 | 71.6 | 54.4 |
| edges | 33.0 | 50.7 | 66.8 | 47.8 |
| dis | 31.4 | 34.7 | 76.5 | 46.0 |
| fft | 29.9 | 29.5 | 74.7 | 50.6 |
| gp | 28.5 | 44.4 | 70.1 | 49.5 |

'only X' = that technique's features alone; 'all_minus X' = every technique except X.
One dev case changes the score by about 3-7 points, so differences below ~7 points are within noise.
