# Track 2 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v2 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`, `k=10`, Judged)

Pairs: 100 (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.30 --loop-backoff`, `k=10`, `max_tokens=1024`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.781 | 0.872 | 0.793 | **0.813** |
| → Vietnamese (vi) | 0.990 | 0.990 | 0.985 | 0.988 |
| → Norwegian (no) | 0.940 | 0.990 | 0.980 | 0.970 |
| → Czech (cs) | 0.950 | 0.945 | 0.940 | 0.945 |
| → Turkish (tr) | 0.950 | 0.920 | 0.890 | 0.919 |
| → Thai (th) | 0.810 | 0.985 | 0.929 | 0.902 |
| → Ukrainian (uk) | 0.880 | 0.880 | 0.850 | 0.870 |
| → Greek (el) | 0.690 | 0.905 | 0.785 | 0.784 |
| → Persian (fa) | 0.570 | 0.950 | 0.920 | 0.770 |
| → Swahili (sw) | 0.820 | 0.555 | 0.320 | 0.488 |
| → Maltese (mt) | 0.210 | 0.595 | 0.330 | 0.317 |
