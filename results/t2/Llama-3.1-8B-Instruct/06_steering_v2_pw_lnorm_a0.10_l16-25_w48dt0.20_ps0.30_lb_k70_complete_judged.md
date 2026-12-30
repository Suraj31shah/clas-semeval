# Track 2 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v2 (`pw_lnorm_a0.10_l16-25_w48dt0.20_ps0.30_lb`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (all 70 validation questions per pair = 7,000 items; exact `by_pair` merge from all 4 `scores.json` files: `Part 1 = 0.840`, `Part 2 = 0.833`, `Part 3 = 0.783`, `Part 4 = 0.803` LSS; unparsed judge ratings: `OR=8`, `LQ=22`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.787 | 0.861 | 0.800 | **0.815** |
| → Vietnamese (vi) | 0.986 | 0.975 | 0.973 | 0.978 |
| → Czech (cs) | 0.943 | 0.964 | 0.957 | 0.955 |
| → Norwegian (no) | 0.913 | 0.959 | 0.956 | 0.942 |
| → Ukrainian (uk) | 0.924 | 0.875 | 0.881 | 0.893 |
| → Turkish (tr) | 0.916 | 0.862 | 0.839 | 0.871 |
| → Thai (th) | 0.776 | 0.939 | 0.886 | 0.861 |
| → Greek (el) | 0.791 | 0.854 | 0.777 | 0.806 |
| → Persian (fa) | 0.591 | 0.925 | 0.946 | 0.784 |
| → Swahili (sw) | 0.801 | 0.599 | 0.432 | 0.574 |
| → Maltese (mt) | 0.231 | 0.659 | 0.355 | 0.347 |

---

## Per-Part Raw Kaggle Reports (25 Pairs × 70 Questions = 1,750 Items Each)

### PART 1 (`0..24`: `ar_to_cs` .. `en_to_uk`, sources: `ar, de, en`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.839 | 0.871 | 0.813 | **0.840** |
| → Vietnamese (vi) | 0.990 | 0.974 | 0.974 | 0.979 |
| → Norwegian (no) | 0.979 | 0.979 | 0.968 | 0.975 |
| → Czech (cs) | 0.962 | 0.983 | 0.974 | 0.973 |
| → Thai (th) | 0.843 | 0.946 | 0.882 | 0.888 |
| → Ukrainian (uk) | 0.929 | 0.845 | 0.857 | 0.875 |
| → Greek (el) | 0.905 | 0.855 | 0.824 | 0.860 |
| → Turkish (tr) | 0.879 | 0.829 | 0.795 | 0.833 |
| → Persian (fa) | 0.619 | 0.926 | 0.948 | 0.800 |
| → Swahili (sw) | 0.814 | 0.665 | 0.402 | 0.575 |
| → Maltese (mt) | 0.364 | 0.589 | 0.245 | 0.352 |

### PART 2 (`25..49`: `en_to_mt` .. `fr_to_tr`, sources: `en, es, fr`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.817 | 0.871 | 0.812 | **0.833** |
| → Czech (cs) | 0.986 | 0.989 | 0.996 | 0.990 |
| → Vietnamese (vi) | 0.986 | 0.996 | 0.979 | 0.987 |
| → Ukrainian (uk) | 0.964 | 0.968 | 0.975 | 0.969 |
| → Norwegian (no) | 0.933 | 0.976 | 0.964 | 0.957 |
| → Greek (el) | 0.921 | 0.961 | 0.907 | 0.929 |
| → Thai (th) | 0.843 | 0.936 | 0.895 | 0.890 |
| → Turkish (tr) | 0.929 | 0.879 | 0.842 | 0.882 |
| → Persian (fa) | 0.607 | 0.943 | 0.968 | 0.802 |
| → Swahili (sw) | 0.819 | 0.595 | 0.464 | 0.593 |
| → Maltese (mt) | 0.305 | 0.638 | 0.387 | 0.404 |

### PART 3 (`50..74`: `ja_to_cs` .. `ru_to_uk`, sources: `ja, ru, zh`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.721 | 0.851 | 0.790 | **0.783** |
| → Vietnamese (vi) | 0.981 | 0.981 | 0.969 | 0.977 |
| → Czech (cs) | 0.890 | 0.936 | 0.919 | 0.915 |
| → Norwegian (no) | 0.829 | 0.914 | 0.925 | 0.887 |
| → Turkish (tr) | 0.886 | 0.857 | 0.829 | 0.857 |
| → Ukrainian (uk) | 0.862 | 0.840 | 0.821 | 0.841 |
| → Thai (th) | 0.586 | 0.968 | 0.929 | 0.786 |
| → Greek (el) | 0.714 | 0.752 | 0.636 | 0.697 |
| → Persian (fa) | 0.462 | 0.910 | 0.928 | 0.691 |
| → Swahili (sw) | 0.786 | 0.582 | 0.429 | 0.564 |
| → Maltese (mt) | 0.057 | 0.682 | 0.354 | 0.138 |

### PART 4 (`75..99`: `ru_to_mt` .. `ko_to_tr`, sources: `hi, ko, ru`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.773 | 0.852 | 0.787 | **0.803** |
| → Vietnamese (vi) | 0.986 | 0.946 | 0.971 | 0.968 |
| → Czech (cs) | 0.950 | 0.954 | 0.950 | 0.951 |
| → Norwegian (no) | 0.905 | 0.960 | 0.962 | 0.941 |
| → Ukrainian (uk) | 0.971 | 0.879 | 0.914 | 0.920 |
| → Turkish (tr) | 0.948 | 0.871 | 0.871 | 0.895 |
| → Persian (fa) | 0.729 | 0.929 | 0.950 | 0.857 |
| → Thai (th) | 0.790 | 0.917 | 0.852 | 0.850 |
| → Greek (el) | 0.607 | 0.900 | 0.789 | 0.745 |
| → Swahili (sw) | 0.786 | 0.569 | 0.423 | 0.556 |
| → Maltese (mt) | 0.186 | 0.712 | 0.399 | 0.323 |
