# Track 2 — `CohereLabs/tiny-aya-global` — Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`, `k=10`, Judged)

Pairs: 100 (`--mode pairwise --alpha 0.085 --layers 18-32 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.20 --loop-backoff`, `k=10`, `max_tokens=1024`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.900 | 0.970 | 0.945 | **0.937** |
| → Ukrainian (uk) | 0.990 | 0.985 | 0.980 | 0.985 |
| → Persian (fa) | 0.950 | 1.000 | 0.995 | 0.981 |
| → Greek (el) | 0.980 | 0.980 | 0.975 | 0.978 |
| → Vietnamese (vi) | 0.970 | 0.980 | 0.975 | 0.975 |
| → Czech (cs) | 0.940 | 0.985 | 0.965 | 0.963 |
| → Turkish (tr) | 0.970 | 0.960 | 0.955 | 0.962 |
| → Maltese (mt) | 0.880 | 0.950 | 0.910 | 0.912 |
| → Norwegian (no) | 0.780 | 0.970 | 0.950 | 0.891 |
| → Thai (th) | 0.790 | 0.965 | 0.910 | 0.882 |
| → Swahili (sw) | 0.750 | 0.925 | 0.835 | 0.831 |
