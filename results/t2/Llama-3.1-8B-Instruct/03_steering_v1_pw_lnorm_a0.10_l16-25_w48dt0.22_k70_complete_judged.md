# Track 2 — `meta-llama/Llama-3.1-8B-Instruct` — Steering v1 (`pw_lnorm_a0.10_l16-25_w48dt0.22`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (all 70 validation questions per pair = 7,000 items; exact target-count weighted merge from 4 × 25-pair Kaggle chunks: `Part 1 = 0.798`, `Part 2 = 0.814`, `Part 3 = 0.716`, `Part 4 = 0.752` LSS; note `cs,el,fa,uk,vi` have 3/2/3/2 pairs and `mt,no,sw,th,tr` have 2/3/2/3 pairs across Parts 1–4)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.714 | 0.845 | 0.764 | **0.771** |
| → Vietnamese (vi) | 0.993 | 0.959 | 0.957 | 0.969 |
| → Czech (cs) | 0.944 | 0.941 | 0.940 | 0.942 |
| → Norwegian (no) | 0.924 | 0.940 | 0.941 | 0.935 |
| → Ukrainian (uk) | 0.869 | 0.879 | 0.873 | 0.874 |
| → Turkish (tr) | 0.936 | 0.799 | 0.795 | 0.839 |
| → Persian (fa) | 0.567 | 0.925 | 0.916 | 0.762 |
| → Greek (el) | 0.649 | 0.783 | 0.670 | 0.696 |
| → Thai (th) | 0.417 | 0.903 | 0.794 | 0.630 |
| → Swahili (sw) | 0.691 | 0.611 | 0.384 | 0.527 |
| → Maltese (mt) | 0.153 | 0.705 | 0.365 | 0.280 |

---

## Per-Part Raw Kaggle Reports (25 Pairs × 70 Questions = 1,750 Items Each)

### PART 1 (`0..24`: `ar_to_cs` .. `en_to_uk`, sources: `ar, de, en`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.765 | 0.858 | 0.779 | **0.798** |
| → Vietnamese (vi) | 0.995 | 0.967 | 0.955 | 0.972 |
| → Czech (cs) | 0.981 | 0.964 | 0.955 | 0.967 |
| → Norwegian (no) | 0.957 | 0.943 | 0.932 | 0.944 |
| → Ukrainian (uk) | 0.852 | 0.879 | 0.881 | 0.870 |
| → Greek (el) | 0.762 | 0.840 | 0.771 | 0.790 |
| → Persian (fa) | 0.595 | 0.940 | 0.919 | 0.783 |
| → Turkish (tr) | 0.821 | 0.736 | 0.707 | 0.752 |
| → Thai (th) | 0.557 | 0.914 | 0.766 | 0.715 |
| → Swahili (sw) | 0.671 | 0.650 | 0.343 | 0.505 |
| → Maltese (mt) | 0.271 | 0.593 | 0.263 | 0.327 |

### PART 2 (`25..49`: `en_to_mt` .. `fr_to_tr`, sources: `en, es, fr`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.767 | 0.885 | 0.799 | **0.814** |
| → Vietnamese (vi) | 1.000 | 0.989 | 0.989 | 0.993 |
| → Czech (cs) | 0.957 | 0.964 | 0.968 | 0.963 |
| → Norwegian (no) | 0.943 | 0.971 | 0.966 | 0.960 |
| → Greek (el) | 0.993 | 0.954 | 0.925 | 0.956 |
| → Ukrainian (uk) | 0.943 | 0.950 | 0.964 | 0.952 |
| → Turkish (tr) | 0.948 | 0.883 | 0.847 | 0.891 |
| → Persian (fa) | 0.621 | 0.928 | 0.917 | 0.794 |
| → Thai (th) | 0.619 | 0.909 | 0.788 | 0.753 |
| → Swahili (sw) | 0.714 | 0.643 | 0.448 | 0.578 |
| → Maltese (mt) | 0.162 | 0.777 | 0.437 | 0.308 |

### PART 3 (`50..74`: `ja_to_cs` .. `ru_to_uk`, sources: `ja, ru, zh`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.647 | 0.797 | 0.721 | **0.716** |
| → Vietnamese (vi) | 0.990 | 0.936 | 0.940 | 0.955 |
| → Czech (cs) | 0.900 | 0.921 | 0.919 | 0.913 |
| → Norwegian (no) | 0.850 | 0.907 | 0.900 | 0.885 |
| → Ukrainian (uk) | 0.819 | 0.850 | 0.810 | 0.826 |
| → Turkish (tr) | 0.986 | 0.718 | 0.732 | 0.795 |
| → Persian (fa) | 0.424 | 0.905 | 0.897 | 0.655 |
| → Greek (el) | 0.576 | 0.562 | 0.437 | 0.517 |
| → Swahili (sw) | 0.579 | 0.561 | 0.289 | 0.430 |
| → Thai (th) | 0.093 | 0.861 | 0.817 | 0.228 |
| → Maltese (mt) | 0.014 | 0.657 | 0.265 | 0.040 |

### PART 4 (`75..99`: `ru_to_mt` .. `ko_to_tr`, sources: `hi, ko, ru`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.678 | 0.839 | 0.756 | **0.752** |
| → Vietnamese (vi) | 0.986 | 0.950 | 0.954 | 0.963 |
| → Norwegian (no) | 0.933 | 0.929 | 0.950 | 0.937 |
| → Czech (cs) | 0.943 | 0.914 | 0.921 | 0.926 |
| → Ukrainian (uk) | 0.893 | 0.854 | 0.864 | 0.870 |
| → Turkish (tr) | 0.967 | 0.812 | 0.843 | 0.869 |
| → Persian (fa) | 0.686 | 0.929 | 0.939 | 0.833 |
| → Thai (th) | 0.338 | 0.919 | 0.804 | 0.567 |
| → Swahili (sw) | 0.757 | 0.586 | 0.409 | 0.548 |
| → Greek (el) | 0.243 | 0.857 | 0.615 | 0.434 |
| → Maltese (mt) | 0.157 | 0.741 | 0.428 | 0.298 |
