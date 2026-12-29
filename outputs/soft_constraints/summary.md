576 test traces on 8 floors.

| Method | Mean (m) | Median (m) | P95 (m) | Within 2 m | Wall crossings / trace | Reseeds / trace |
|---|---|---|---|---|---|---|
| Pure PDR | 4.622 | 3.99 | 17.42 | 23.6% | 4.14 | 0.00 |
| PF-Hard | 3.317 | 2.37 | 13.22 | 42.5% | 0.08 | 0.00 |
| Distance (original) | 3.575 | 2.49 | 14.64 | 41.2% | 0.08 | 0.00 |
| Distance (tuned) | 3.344 | 2.38 | 13.21 | 42.4% | 0.08 | 0.00 |
| Direction (tuned) | 3.303 | 2.37 | 13.23 | 42.4% | 0.08 | 0.00 |
| Visibility (tuned) | 3.305 | 2.37 | 13.12 | 42.5% | 0.08 | 0.00 |
| Centerline (tuned) | 3.315 | 2.38 | 13.15 | 42.3% | 0.08 | 0.00 |
| Direction + Visibility | 3.326 | 2.37 | 13.32 | 42.5% | 0.07 | 0.00 |
| Direction (strength 1) | 3.401 | 2.40 | 13.76 | 41.9% | 0.07 | 0.00 |
| Visibility (strength 1) | 4.073 | 2.72 | 19.15 | 37.4% | 0.08 | 0.00 |
| Centerline (strength 1) | 3.656 | 2.61 | 15.34 | 38.9% | 0.08 | 0.00 |

Mean is averaged over traces; median, P95 and hit rate are pooled over waypoints.

Paired comparison with PF-Hard (negative = better):

| Method | Difference (m) | 95% CI, traces | 95% CI, whole floors | Relative | Better traces | Better floors | Holm p |
|---|---|---|---|---|---|---|---|
| Distance (original) | +0.258 | [+0.136, +0.400] | [+0.104, +0.419] | +7.8% | 33% | 1/8 | <0.001 |
| Distance (tuned) | +0.026 | [-0.042, +0.110] | [-0.039, +0.106] | +0.8% | 44% | 2/8 | 0.033 |
| Direction (tuned) | -0.015 | [-0.063, +0.032] | [-0.069, +0.060] | -0.4% | 49% | 4/8 | 1.000 |
| Visibility (tuned) | -0.013 | [-0.071, +0.050] | [-0.061, +0.047] | -0.4% | 53% | 4/8 | 0.982 |
| Centerline (tuned) | -0.003 | [-0.049, +0.044] | [-0.043, +0.050] | -0.1% | 41% | 4/8 | <0.001 |
| Direction + Visibility | +0.009 | [-0.063, +0.088] | [-0.058, +0.118] | +0.3% | 48% | 3/8 | 1.000 |
| Direction (strength 1) | +0.084 | [+0.009, +0.158] | [-0.014, +0.234] | +2.5% | 41% | 2/8 | <0.001 |
| Visibility (strength 1) | +0.756 | [+0.469, +1.067] | [+0.542, +0.985] | +22.8% | 29% | 0/8 | <0.001 |
| Centerline (strength 1) | +0.339 | [+0.208, +0.469] | [+0.104, +0.634] | +10.2% | 30% | 1/8 | <0.001 |

Mean error per floor (m):

| Floor | Traces | Pure PDR | PF-Hard | Distance (original) | Distance (tuned) | Direction (tuned) | Visibility (tuned) | Centerline (tuned) | Direction + Visibility | Direction (strength 1) | Visibility (strength 1) | Centerline (strength 1) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| site1/B1 | 117 | 4.11 | 3.39 | 3.60 | 3.41 | 3.32 | 3.37 | 3.39 | 3.31 | 3.35 | 4.12 | 3.68 |
| site1/F2 | 105 | 4.41 | 3.75 | 3.72 | 3.66 | 3.64 | 3.66 | 3.68 | 3.69 | 3.72 | 4.06 | 3.67 |
| site1/F4 | 110 | 4.31 | 2.78 | 3.09 | 2.75 | 2.74 | 2.73 | 2.72 | 2.68 | 2.79 | 3.87 | 3.10 |
| site2/F1 | 91 | 5.12 | 3.97 | 4.57 | 4.15 | 4.08 | 4.06 | 4.06 | 4.05 | 4.37 | 4.56 | 4.96 |
| site2/F2 | 41 | 4.08 | 2.85 | 3.19 | 2.85 | 2.86 | 2.88 | 2.81 | 2.95 | 2.86 | 3.97 | 2.85 |
| site2/F4 | 23 | 6.02 | 2.59 | 2.69 | 2.60 | 2.60 | 2.61 | 2.63 | 2.60 | 2.71 | 3.06 | 3.35 |
| site2/F6 | 62 | 5.70 | 3.25 | 3.61 | 3.40 | 3.36 | 3.34 | 3.32 | 3.42 | 3.49 | 4.24 | 3.54 |
| site2/F8 | 27 | 4.42 | 2.75 | 2.76 | 2.77 | 2.72 | 2.63 | 2.79 | 3.15 | 2.82 | 3.78 | 3.15 |
