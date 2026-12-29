# Track 2 — `CohereLabs/tiny-aya-global` — Steering v1 (`pw_lnorm_a0.08_half_w48dt0.22`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (all 70 validation questions per pair = 7,000 items; exact target-count weighted merge from 4 × 25-pair Kaggle chunks: `Part 1 = 0.934`, `Part 2 = 0.950`, `Part 3 = 0.792`, `Part 4 = 0.890` LSS; note `cs,el,fa,uk,vi` have 3/2/3/2 pairs and `mt,no,sw,th,tr` have 2/3/2/3 pairs across Parts 1–4)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.875 | 0.903 | 0.896 | **0.892** |
| → Vietnamese (vi) | 0.963 | 0.960 | 0.962 | 0.962 |
| → Greek (el) | 0.980 | 0.933 | 0.938 | 0.950 |
| → Ukrainian (uk) | 0.952 | 0.936 | 0.943 | 0.943 |
| → Czech (cs) | 0.923 | 0.919 | 0.920 | 0.921 |
| → Thai (th) | 0.907 | 0.933 | 0.898 | 0.913 |
| → Persian (fa) | 0.803 | 0.973 | 0.977 | 0.910 |
| → Norwegian (no) | 0.824 | 0.934 | 0.938 | 0.896 |
| → Turkish (tr) | 0.929 | 0.864 | 0.882 | 0.891 |
| → Maltese (mt) | 0.795 | 0.810 | 0.789 | 0.798 |
| → Swahili (sw) | 0.678 | 0.773 | 0.714 | 0.720 |

---

## Per-Part Raw Kaggle Reports (25 Pairs × 70 Questions = 1,750 Items Each)

### PART 1 (`0..24`: `ar_to_cs` .. `en_to_uk`, sources: `ar, de, en`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.924 | 0.942 | 0.935 | **0.934** |
| → Vietnamese (vi) | 0.990 | 0.981 | 0.990 | 0.987 |
| → Czech (cs) | 0.990 | 0.971 | 0.979 | 0.980 |
| → Ukrainian (uk) | 0.986 | 0.971 | 0.979 | 0.979 |
| → Greek (el) | 0.990 | 0.974 | 0.971 | 0.978 |
| → Persian (fa) | 0.852 | 0.986 | 0.995 | 0.940 |
| → Norwegian (no) | 0.843 | 0.961 | 0.975 | 0.922 |
| → Thai (th) | 0.900 | 0.936 | 0.871 | 0.902 |
| → Maltese (mt) | 0.929 | 0.889 | 0.849 | 0.887 |
| → Turkish (tr) | 0.907 | 0.854 | 0.861 | 0.873 |
| → Swahili (sw) | 0.757 | 0.818 | 0.757 | 0.776 |

### PART 2 (`25..49`: `en_to_mt` .. `fr_to_tr`, sources: `en, es, fr`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.950 | 0.955 | 0.945 | **0.950** |
| → Greek (el) | 1.000 | 0.993 | 0.993 | 0.995 |
| → Czech (cs) | 0.986 | 1.000 | 1.000 | 0.995 |
| → Vietnamese (vi) | 1.000 | 0.982 | 0.989 | 0.990 |
| → Ukrainian (uk) | 0.993 | 0.986 | 0.989 | 0.989 |
| → Norwegian (no) | 0.957 | 0.993 | 0.998 | 0.982 |
| → Thai (th) | 0.962 | 0.955 | 0.924 | 0.947 |
| → Turkish (tr) | 0.957 | 0.931 | 0.926 | 0.938 |
| → Maltese (mt) | 0.948 | 0.908 | 0.900 | 0.918 |
| → Persian (fa) | 0.821 | 0.971 | 0.971 | 0.916 |
| → Swahili (sw) | 0.890 | 0.881 | 0.830 | 0.866 |

### PART 3 (`50..74`: `ja_to_cs` .. `ru_to_uk`, sources: `ja, ru, zh`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.770 | 0.810 | 0.798 | **0.792** |
| → Vietnamese (vi) | 0.938 | 0.943 | 0.929 | 0.936 |
| → Greek (el) | 0.981 | 0.904 | 0.905 | 0.929 |
| → Thai (th) | 0.864 | 0.896 | 0.892 | 0.884 |
| → Ukrainian (uk) | 0.881 | 0.855 | 0.860 | 0.865 |
| → Persian (fa) | 0.700 | 0.952 | 0.952 | 0.850 |
| → Turkish (tr) | 0.886 | 0.764 | 0.782 | 0.807 |
| → Czech (cs) | 0.824 | 0.800 | 0.792 | 0.805 |
| → Norwegian (no) | 0.636 | 0.793 | 0.804 | 0.736 |
| → Maltese (mt) | 0.407 | 0.507 | 0.439 | 0.447 |
| → Swahili (sw) | 0.343 | 0.486 | 0.398 | 0.401 |

### PART 4 (`75..99`: `ru_to_mt` .. `ko_to_tr`, sources: `hi, ko, ru`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.858 | 0.906 | 0.907 | **0.890** |
| → Ukrainian (uk) | 0.964 | 0.954 | 0.968 | 0.962 |
| → Persian (fa) | 0.864 | 0.986 | 0.993 | 0.944 |
| → Vietnamese (vi) | 0.921 | 0.932 | 0.943 | 0.932 |
| → Czech (cs) | 0.907 | 0.936 | 0.946 | 0.929 |
| → Turkish (tr) | 0.943 | 0.871 | 0.917 | 0.909 |
| → Thai (th) | 0.886 | 0.933 | 0.895 | 0.904 |
| → Norwegian (no) | 0.805 | 0.952 | 0.943 | 0.895 |
| → Greek (el) | 0.943 | 0.856 | 0.885 | 0.893 |
| → Maltese (mt) | 0.810 | 0.860 | 0.873 | 0.847 |
| → Swahili (sw) | 0.638 | 0.826 | 0.779 | 0.739 |
