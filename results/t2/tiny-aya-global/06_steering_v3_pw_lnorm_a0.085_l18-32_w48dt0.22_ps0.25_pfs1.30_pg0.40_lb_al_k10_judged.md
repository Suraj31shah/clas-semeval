# Track 2 — `CohereLabs/tiny-aya-global` — Steering v3 (`pw_lnorm_a0.085_l18-32_w48dt0.22_ps0.25_pfs1.30_pg0.40_lb_al`, `k=10`, Judged)

Pairs: 100 (`--mode pairwise --alpha 0.085 --layers 18-32 --match-layer-norm --steer-window 48 --decay --tail-scale 0.22 --prompt-scale 0.25 --prefill-scale 1.30 --proj-gain 0.40 --loop-backoff --anti-loop`, `k=10`, `max_tokens=1024`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.918 | 0.982 | 0.969 | **0.955** |
| → Ukrainian (uk) | 1.000 | 0.990 | 1.000 | 0.997 |
| → Persian (fa) | 0.980 | 1.000 | 1.000 | 0.993 |
| → Greek (el) | 0.990 | 0.990 | 0.990 | 0.990 |
| → Vietnamese (vi) | 0.980 | 0.990 | 0.995 | 0.988 |
| → Czech (cs) | 0.940 | 0.995 | 0.980 | 0.971 |
| → Turkish (tr) | 0.960 | 0.975 | 0.965 | 0.967 |
| → Maltese (mt) | 0.910 | 0.985 | 0.965 | 0.952 |
| → Thai (th) | 0.920 | 0.965 | 0.945 | 0.943 |
| → Norwegian (no) | 0.790 | 1.000 | 0.985 | 0.914 |
| → Swahili (sw) | 0.710 | 0.925 | 0.865 | 0.823 |
