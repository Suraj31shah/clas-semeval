# Track 2 — `CohereLabs/tiny-aya-global` — Steering v2 (`pw_lnorm_a0.085_l18-32_w48dt0.20_ps0.20_lb`, Complete `k=70` / 7,000 Items, Judged)

Pairs: 100 (all 70 validation questions per pair = 7,000 items; exact target-count weighted merge from 4 × 25-pair Kaggle chunks: `Part 1 = 0.951`, `Part 2 = 0.945`, `Part 3 = 0.891`, `Part 4 = 0.909` LSS; note `cs,el,fa,uk,vi` have 3/2/3/2 pairs and `mt,no,sw,th,tr` have 2/3/2/3 pairs across Parts 1–4)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.879 | 0.955 | 0.943 | **0.924** |
| → Ukrainian (uk) | 0.977 | 0.987 | 0.986 | 0.983 |
| → Greek (el) | 0.973 | 0.974 | 0.981 | 0.976 |
| → Vietnamese (vi) | 0.960 | 0.972 | 0.978 | 0.970 |
| → Czech (cs) | 0.941 | 0.980 | 0.977 | 0.966 |
| → Persian (fa) | 0.821 | 0.984 | 0.992 | 0.925 |
| → Norwegian (no) | 0.817 | 0.979 | 0.981 | 0.919 |
| → Turkish (tr) | 0.919 | 0.912 | 0.923 | 0.918 |
| → Thai (th) | 0.837 | 0.948 | 0.915 | 0.898 |
| → Maltese (mt) | 0.833 | 0.929 | 0.891 | 0.882 |
| → Swahili (sw) | 0.707 | 0.891 | 0.806 | 0.794 |

---

## Per-Part Raw Kaggle Reports (25 Pairs × 70 Questions = 1,750 Items Each)

### PART 1 (`0..24`: `ar_to_cs` .. `en_to_uk`, sources: `ar, de, en`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.921 | 0.972 | 0.963 | **0.951** |
| → Ukrainian (uk) | 0.995 | 0.995 | 0.995 | 0.995 |
| → Czech (cs) | 0.990 | 0.995 | 0.993 | 0.993 |
| → Greek (el) | 0.981 | 0.993 | 0.993 | 0.989 |
| → Vietnamese (vi) | 0.967 | 0.971 | 0.976 | 0.971 |
| → Persian (fa) | 0.871 | 0.986 | 0.995 | 0.947 |
| → Maltese (mt) | 0.929 | 0.957 | 0.954 | 0.946 |
| → Norwegian (no) | 0.857 | 0.996 | 0.996 | 0.945 |
| → Turkish (tr) | 0.900 | 0.932 | 0.939 | 0.923 |
| → Thai (th) | 0.836 | 0.968 | 0.929 | 0.907 |
| → Swahili (sw) | 0.779 | 0.886 | 0.796 | 0.818 |

### PART 2 (`25..49`: `en_to_mt` .. `fr_to_tr`, sources: `en, es, fr`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.925 | 0.962 | 0.948 | **0.945** |
| → Ukrainian (uk) | 0.993 | 0.993 | 0.989 | 0.992 |
| → Greek (el) | 0.979 | 0.993 | 0.993 | 0.988 |
| → Czech (cs) | 0.964 | 0.996 | 0.993 | 0.984 |
| → Norwegian (no) | 0.971 | 0.986 | 0.990 | 0.982 |
| → Vietnamese (vi) | 0.993 | 0.968 | 0.986 | 0.982 |
| → Maltese (mt) | 0.943 | 0.947 | 0.928 | 0.939 |
| → Persian (fa) | 0.821 | 0.989 | 0.993 | 0.927 |
| → Turkish (tr) | 0.919 | 0.936 | 0.924 | 0.926 |
| → Thai (th) | 0.890 | 0.957 | 0.912 | 0.919 |
| → Swahili (sw) | 0.819 | 0.900 | 0.840 | 0.852 |

### PART 3 (`50..74`: `ja_to_cs` .. `ru_to_uk`, sources: `ja, ru, zh`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.817 | 0.945 | 0.923 | **0.891** |
| → Ukrainian (uk) | 0.971 | 0.983 | 0.981 | 0.979 |
| → Greek (el) | 0.976 | 0.964 | 0.973 | 0.971 |
| → Vietnamese (vi) | 0.948 | 0.986 | 0.979 | 0.970 |
| → Czech (cs) | 0.900 | 0.969 | 0.955 | 0.940 |
| → Persian (fa) | 0.762 | 0.979 | 0.986 | 0.896 |
| → Turkish (tr) | 0.893 | 0.875 | 0.874 | 0.881 |
| → Thai (th) | 0.743 | 0.925 | 0.889 | 0.845 |
| → Norwegian (no) | 0.600 | 0.961 | 0.961 | 0.800 |
| → Maltese (mt) | 0.621 | 0.886 | 0.777 | 0.745 |
| → Swahili (sw) | 0.521 | 0.846 | 0.723 | 0.669 |

### PART 4 (`75..99`: `ru_to_mt` .. `ko_to_tr`, sources: `hi, ko, ru`)

| scope | LFS | OR | LQ | LSS |
|---|---|---|---|---|
| **overall** | 0.851 | 0.943 | 0.938 | **0.909** |
| → Ukrainian (uk) | 0.943 | 0.975 | 0.979 | 0.965 |
| → Vietnamese (vi) | 0.936 | 0.957 | 0.971 | 0.955 |
| → Greek (el) | 0.950 | 0.942 | 0.961 | 0.951 |
| → Czech (cs) | 0.907 | 0.957 | 0.968 | 0.943 |
| → Persian (fa) | 0.836 | 0.982 | 0.996 | 0.932 |
| → Turkish (tr) | 0.948 | 0.898 | 0.945 | 0.930 |
| → Thai (th) | 0.848 | 0.940 | 0.926 | 0.903 |
| → Norwegian (no) | 0.781 | 0.971 | 0.976 | 0.900 |
| → Maltese (mt) | 0.800 | 0.921 | 0.887 | 0.867 |
| → Swahili (sw) | 0.671 | 0.914 | 0.833 | 0.793 |
