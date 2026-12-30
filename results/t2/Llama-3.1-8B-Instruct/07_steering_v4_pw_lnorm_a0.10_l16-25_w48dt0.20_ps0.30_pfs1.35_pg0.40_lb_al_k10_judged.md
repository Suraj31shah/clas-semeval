# Track 2 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v4 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_pfs1.35_pg0.40_lb_al`, `k=10`, Judged)

Pairs: 100 (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.30 --prefill-scale 1.35 --proj-gain 0.40 --loop-backoff --anti-loop`, `k=10`, `max_tokens=1024`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.793 | 0.928 | 0.838 | **0.849** |
| → Vietnamese (vi) | 0.990 | 1.000 | 0.990 | 0.993 |
| → Czech (cs) | 0.980 | 0.995 | 0.985 | 0.987 |
| → Norwegian (no) | 0.920 | 0.980 | 0.980 | 0.959 |
| → Turkish (tr) | 0.960 | 0.940 | 0.898 | 0.932 |
| → Ukrainian (uk) | 0.910 | 0.950 | 0.930 | 0.930 |
| → Thai (th) | 0.790 | 0.980 | 0.920 | 0.889 |
| → Greek (el) | 0.770 | 0.970 | 0.855 | 0.857 |
| → Persian (fa) | 0.510 | 0.955 | 0.925 | 0.734 |
| → Swahili (sw) | 0.890 | 0.760 | 0.480 | 0.663 |
| → Maltese (mt) | 0.210 | 0.755 | 0.414 | 0.353 |
