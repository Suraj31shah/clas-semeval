# Track 2 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v3 (`pw_lnorm_v3_safelb_a0.10_l16-25_w48dt0.20_ps0.30`, `k=10`, Judged)

Pairs: 100 (`--mode pairwise --alpha 0.10 --layers 16-25 --match-layer-norm --steer-window 48 --decay --tail-scale 0.20 --prompt-scale 0.30` + `SafeBackoff` with `warmup_steps=20, loop_floor=0.15`, `k=10`, `max_tokens=1024`)

Note: Highest `LFS` achieved (`0.817` vs `v2` `0.781`, `+0.036`; `el` `0.690→0.910`, `th` `0.810→0.880`), but `OR` (`0.872→0.840`) and `LQ` (`0.793→0.768`) dropped because `loop_floor=0.15` + recovery kept `el` and `sw` looping instead of breaking cleanly to `0.0x`, slightly lowering overall `LSS` (`0.813→0.807`). Proceeding with **`v2` (`0.813`)** for `k=70`.

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.817 | 0.840 | 0.768 | **0.807** |
| → Vietnamese (vi) | 1.000 | 0.970 | 0.975 | 0.981 |
| → Czech (cs) | 0.970 | 0.955 | 0.930 | 0.951 |
| → Norwegian (no) | 0.940 | 0.960 | 0.945 | 0.948 |
| → Turkish (tr) | 0.980 | 0.925 | 0.890 | 0.930 |
| → Thai (th) | 0.880 | 0.970 | 0.910 | 0.919 |
| → Ukrainian (uk) | 0.920 | 0.860 | 0.850 | 0.876 |
| → Persian (fa) | 0.550 | 0.955 | 0.940 | 0.764 |
| → Greek (el) | 0.910 | 0.705 | 0.655 | 0.742 |
| → Swahili (sw) | 0.800 | 0.518 | 0.270 | 0.436 |
| → Maltese (mt) | 0.220 | 0.580 | 0.320 | 0.319 |
