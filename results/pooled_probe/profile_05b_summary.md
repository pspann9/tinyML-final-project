20 questions, 6720 (question, layer, query head) rows

**By head type (0.5B video gates, s0.5); means over question x layer x query head**

| group | n | sink | recent | text (c) | visual out (d) | (d) answer pos | needle (e) | (e) answer pos | (e)/(d) | (e)/(d) ÷ needle frame share | eff. frames | frames for 80% | eff. patches/frame | eff. patches (agg) | top-10 patch idx share | quadrant H (max 1.39) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| streaming | 3360 | 0.460 | 0.490 | 0.000 | 0.050 | 0.018 | 0.009 | 0.002 | 0.100 | 3.793 | 38.5 | 30.6 | 70.6 | 141.8 | 0.227 | 1.236 |
| retrieval | 3360 | 0.349 | 0.530 | 0.000 | 0.120 | 0.062 | 0.013 | 0.003 | 0.107 | 4.112 | 35.4 | 26.6 | 85.2 | 132.5 | 0.261 | 1.238 |
| all | 6720 | 0.405 | 0.510 | 0.000 | 0.085 | 0.040 | 0.011 | 0.002 | 0.103 | 3.953 | 36.3 | 27.8 | 80.9 | 135.3 | 0.251 | 1.237 |

**By layer band**

| group | n | sink | recent | text (c) | visual out (d) | (d) answer pos | needle (e) | (e) answer pos | (e)/(d) | (e)/(d) ÷ needle frame share | eff. frames | frames for 80% | eff. patches/frame | eff. patches (agg) | top-10 patch idx share | quadrant H (max 1.39) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| streaming layers 0-7 | 560 | 0.393 | 0.576 | 0.000 | 0.031 | 0.015 | 0.001 | 0.000 | 0.027 | 0.974 | 45.7 | 32.4 | 79.6 | 154.4 | 0.191 | 1.225 |
| streaming layers 8-15 | 1120 | 0.416 | 0.546 | 0.000 | 0.038 | 0.011 | 0.006 | 0.001 | 0.103 | 3.966 | 40.2 | 31.4 | 83.0 | 151.5 | 0.202 | 1.267 |
| streaming layers 16-23 | 1680 | 0.512 | 0.423 | 0.000 | 0.065 | 0.024 | 0.013 | 0.003 | 0.122 | 4.620 | 36.8 | 30.0 | 64.3 | 136.1 | 0.243 | 1.226 |
| retrieval layers 0-7 | 1680 | 0.214 | 0.643 | 0.000 | 0.143 | 0.093 | 0.005 | 0.003 | 0.032 | 1.172 | 33.0 | 23.4 | 94.8 | 131.8 | 0.264 | 1.234 |
| retrieval layers 8-15 | 1120 | 0.508 | 0.420 | 0.000 | 0.072 | 0.022 | 0.018 | 0.001 | 0.182 | 7.106 | 34.8 | 27.6 | 79.0 | 139.2 | 0.244 | 1.233 |
| retrieval layers 16-23 | 560 | 0.439 | 0.412 | 0.000 | 0.149 | 0.048 | 0.027 | 0.007 | 0.179 | 6.946 | 42.7 | 34.8 | 63.4 | 128.2 | 0.267 | 1.253 |

**By task**

| group | n | sink | recent | text (c) | visual out (d) | (d) answer pos | needle (e) | (e) answer pos | (e)/(d) | (e)/(d) ÷ needle frame share | eff. frames | frames for 80% | eff. patches/frame | eff. patches (agg) | top-10 patch idx share | quadrant H (max 1.39) |
|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|---|
| streaming ret_edit1 | 1176 | 0.458 | 0.480 | 0.000 | 0.062 | 0.023 | 0.015 | 0.004 | 0.146 | 5.520 | 34.9 | 29.3 | 57.2 | 125.4 | 0.279 | 1.181 |
| streaming ret_insert1 | 1176 | 0.470 | 0.494 | 0.000 | 0.036 | 0.014 | 0.002 | 0.001 | 0.060 | 2.476 | 43.0 | 31.4 | 80.6 | 155.4 | 0.183 | 1.278 |
| streaming ret_insert2 | 1008 | 0.450 | 0.497 | 0.000 | 0.053 | 0.018 | 0.008 | 0.002 | 0.093 | 3.316 | 40.0 | 31.7 | 80.7 | 153.3 | 0.192 | 1.279 |
| retrieval ret_edit1 | 1176 | 0.343 | 0.523 | 0.000 | 0.133 | 0.067 | 0.018 | 0.004 | 0.146 | 5.704 | 34.8 | 26.6 | 75.1 | 121.2 | 0.300 | 1.195 |
| retrieval ret_insert1 | 1176 | 0.359 | 0.538 | 0.000 | 0.103 | 0.058 | 0.006 | 0.002 | 0.067 | 2.778 | 36.1 | 26.2 | 93.6 | 141.6 | 0.229 | 1.268 |
| retrieval ret_insert2 | 1008 | 0.345 | 0.529 | 0.000 | 0.126 | 0.060 | 0.015 | 0.003 | 0.107 | 3.812 | 35.4 | 26.9 | 89.6 | 137.9 | 0.242 | 1.263 |

**Query heads with the most visual mass outside sink+recent**

| layer | q head | kind | (d) | (e) | (e)/(d) | eff. frames | eff. patches/frame | eff. patches agg |
|---|---|---|---|---|---|---|---|---|
| 0 | 3 | retrieval | 1.000 | 0.060 | 0.060 | 3.7 | 166.6 | 183.8 |
| 0 | 4 | retrieval | 0.978 | 0.014 | 0.014 | 3.4 | 137.8 | 165.0 |
| 0 | 8 | retrieval | 0.734 | 0.030 | 0.040 | 52.4 | 103.9 | 150.2 |
| 1 | 3 | retrieval | 0.488 | 0.014 | 0.027 | 54.4 | 8.5 | 9.8 |
| 0 | 11 | retrieval | 0.470 | 0.008 | 0.017 | 18.4 | 120.7 | 168.3 |
| 0 | 0 | retrieval | 0.440 | 0.024 | 0.049 | 4.1 | 170.8 | 188.2 |
| 23 | 10 | retrieval | 0.436 | 0.037 | 0.081 | 51.0 | 76.4 | 146.9 |
| 4 | 9 | retrieval | 0.424 | 0.020 | 0.049 | 39.4 | 83.3 | 112.1 |
| 2 | 12 | retrieval | 0.408 | 0.012 | 0.029 | 60.5 | 22.0 | 28.6 |
| 23 | 9 | retrieval | 0.403 | 0.041 | 0.097 | 50.4 | 74.8 | 145.1 |
| 23 | 11 | retrieval | 0.393 | 0.039 | 0.092 | 51.0 | 67.5 | 125.7 |
| 23 | 13 | retrieval | 0.376 | 0.053 | 0.127 | 48.1 | 51.8 | 108.3 |

questions whose needle falls between sampled frames (no (e)): 0

heatmap: results/pooled_probe/profile_05b_visual_mass.png
