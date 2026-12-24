<p align="center">
  <img src="assets/header.jpg" alt="nbhurdle-silicon header banner" width="100%" />
</p>

# nbhurdle-silicon

**Raw Apple Silicon ARM64+NEON Negative Binomial (NB2) & Logit–Zero-Truncated-NB2 Hurdle Engine for Healthcare Utilization Count Data**

A standalone **33,168-byte** (`32.4 KiB`) raw Python-emitted AArch64+NEON Mach-O executable (`dist/nbhurdle_arm64`) with **zero `libc`/`libm` imports** (pure Darwin ARM64 syscalls via `SVC #0x80`), estimating survey-weighted **Poisson**, **NB2 (`Stata nbreg`)**, and **Two-Part Logit–ZTNB2 Hurdle (`R pscl::hurdle`)** count models with **PSU-clustered Liang–Zeger sandwich SEs**, **extensive/intensive margin AME decompositions**, **cluster-robust Vuong tests**, and **B = 500 stratified-cluster Rao–Wu bootstrap refits** on the real **AHRQ MEPS 2024 Full-Year Consolidated PUF (`HC-256`)**.

---

## Performance Summary (Apple M4, macOS 27.3.1)

Every benchmark runs the **exact same algorithm, input binary (`NBH1`), and `CNTVCT_EL0` compute-timer boundaries** (Poisson MLE + NB2 MLE + Binary Logit MLE + ZTNB2 MLE + 3× PSU-clustered sandwich SEs + combined AMEs + cluster Vuong + **B = 500 Rao–Wu stratified-cluster bootstrap refits** = **1,504 converged nonlinear MLEs per run** on `N = 14,908`, `K = 12`, `G = 264` PSUs across `S = 105` strata). Interleaved across 5 repetitions after 1 warmup (`CNTFRQ_EL0 = 1,000,000,000 Hz`).

<p align="center">
  <img src="assets/nbhurdle_benchmark.png" alt="Benchmark and MEPS 2024 Hurdle AME Decomposition" width="100%" />
</p>

### Interleaved Timing Receipts (Median over 5 Interleaved Reps; Full Unextrapolated B = 500 Bootstrap)

| Outcome (`MEPS 2024 HC-256`) | ARM64+NEON Kernel (`32.4 KiB`, 0 imports) | Fair NEON-C (`-O3 -mcpu=native`) | Scalar-C (`-O3 -fno-vec`) | Python / SciPy (`NumPy + gammaln`) | ARM64 vs NEON-C | ARM64 vs Scalar-C | ARM64 vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Office Visits (`OBTOTV24`)** | **1,407.1 ms** *(wall 1,412.2 ms)* | 3,456.2 ms | 9,883.9 ms | 28,907.9 ms | **2.46×** | **7.02×** | **20.5×** |
| **ER Visits (`ERTOT24`)** | **1,183.7 ms** *(wall 1,188.3 ms)* | 2,824.2 ms | 8,234.1 ms | 23,861.5 ms | **2.39×** | **6.96×** | **20.2×** |

### Why Raw ARM64+NEON Beats Fair `-O3 -mcpu=native` NEON-C Cleanly
1. **Zero-Gamma Integer-Count Prefix Tables (`A0 - lfact`, `A1`, `A2`):** For integer visit counts $y_i \in \{0, 1, \dots, Y_{\max}\}$ and dispersion $\alpha = e^\delta$, the NB2 gamma ratios collapse to finite elementary sums $\sum_{j=0}^{y_i-1} \ln(1 + \alpha j)$, $\sum \frac{\alpha j}{1+\alpha j}$, and $\sum \frac{\alpha j}{(1+\alpha j)^2}$ — zero `lgamma`/`digamma`/`trigamma` library calls, zero $\alpha \to 0$ cancellation, and $O(Y_{\max})$ L1-resident table construction (shared fairly across ARM64, NEON-C, and Scalar-C).
2. **16-Accumulator (`v16..v31`) `4×4` Register-Blocked Symmetric Gram Kernel (`gram_4x4_neon`):** Computes $X^T \operatorname{diag}(h) X$ in `4×4` tiles (`2×`-unrolled `LDP Q` streaming, 16 independent FP64 NEON accumulators, zero spills, 32 `FMLA.2D` per 18 loads on off-diagonal tiles), cutting memory passes over the Hessian weight vector from $K(K+1)/2 = 78$ passes (in NEON-C) down to just **6 tile passes**.
3. **4-Wide Interleaved `exp_4d` & `log1p_4d` with Hoisted Estrin Constants:** Runs 2 `Q` registers (4 FP64 lanes) in lockstep through degree-13 (`exp`) and degree-9 (`ln` via $z=(m-1)/(m+1)$) Estrin polynomial trees with zero nested stack spills, saturating all 4 Apple M4 FP64 NEON pipelines.
4. **Single-Pass `4-Q` (`8`-Double) `LDP Q` Streaming `compute_eta_neon` + `8`-Accumulator `dot4_cols_neon`:** Eliminates $K-1$ redundant read/write passes over $\eta = X\beta$ and reads gradient weight vectors $4\times$ fewer times.

---

## Empirical Application: Real AHRQ MEPS 2024 Healthcare Utilization (`HC-256`)

All data are drawn directly from the official **AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Data File (`HC-256`)**, pinned by SHA-256 in [`data/manifest.json`](data/manifest.json):
- **Analytic Sample:** `N = 14,908` U.S. adults (`AGE24X >= 18`, positive survey weight `PERWT24F > 0`, complete perceived health `RTHLTH53` and Census region `REGION24`) across **`105` variance strata (`VARSTR`)**, **`264` PSUs (`VARSTR × VARPSU`)**, and **`8,944` households (`DUID`)**, weighted by normalized `PERWT24F`.
- **Office-Based Provider Visits (`OBTOTV24`):** Weighted mean `7.811` visits/year, weighted variance `189.76` (**24.3× overdispersion**), `25.57%` weighted zeros, max `216`.
- **Emergency Room Visits (`ERTOT24`):** Weighted mean `0.211` visits/year, weighted variance `0.423` (**2.00× overdispersion**), `85.53%` weighted zeros, max `22`.

### Model Comparison: Poisson vs. NB2 vs. Hurdle-NB2 (MEPS 2024)

| Outcome | Model | Params ($k$) | Log-Likelihood | AIC | BIC | Dispersion $\hat{\alpha}$ | Cluster-Vuong $Z$ (Hurdle vs NB2) |
|---|---|---:|---:|---:|---:|---:|---:|
| **`OBTOTV24`** | Poisson | 12 | -111,726.39 | 223,476.79 | 223,568.11 | — | — |
| **`OBTOTV24`** | NB2 | 13 | -42,871.11 | 85,768.22 | 85,867.15 | 1.8651 | — |
| **`OBTOTV24`** | **Hurdle-NB2 (Logit + ZTNB2)** | 25 | **-42,246.17** | **84,542.34** | **84,732.59** | 2.8337 | **+10.44** (BIC: **+9.47**) |
| **`ERTOT24`** | Poisson | 12 | -8,049.60 | 16,123.20 | 16,214.52 | — | — |
| **`ERTOT24`** | NB2 | 13 | -7,542.24 | 15,110.47 | **15,209.40** | 2.0278 | — |
| **`ERTOT24`** | **Hurdle-NB2 (Logit + ZTNB2)** | 25 | **-7,515.92** | **15,081.83** | 15,272.08 | 10.0583 | **+2.69** (BIC: -3.20) |

**Key Health-Economics Findings:**
1. **Two-part separation dominates office-based care (`OBTOTV24`), but not BIC-penalized acute ER care (`ERTOT24`):** For office visits, Hurdle-NB2 beats single-index NB2 decisively on both AIC ($\Delta\text{AIC} = -1,225.9$) and BIC ($\Delta\text{BIC} = -1,134.6$, PSU-clustered BIC-Vuong $Z = +9.47$), reflecting distinct extensive-margin access barriers vs. intensive-margin treatment volume. For acute ER visits (`85.5%` weighted zeros), Hurdle improves AIC by `-28.6` (raw cluster-Vuong $+2.69$), whereas BIC favors parsimonious NB2 ($Z_{\text{BIC}} = -3.20$).
2. **Uninsurance sharply depresses office visits on BOTH margins:** Being uninsured (vs. private coverage) is associated with `-7.26` fewer office visits/year (95% Rao–Wu CI `[-10.52, -4.94]`), split between `-2.28` on the extensive margin (`γ = -1.767`) and `-4.98` on the intensive margin (`β₊ = -0.769`).
3. **Chronic illness and fair/poor health drive heavy intensive utilization:** Fair/poor perceived health (`+4.98` office visits/yr; `+0.274` ER visits/yr) and diagnosed chronic conditions (`+2.03` office visits/yr; `+0.099` ER visits/yr) dominate conditional utilization intensity.

### Full Estimates: Office-Based Visits (`OBTOTV24`, N = 14,908, 264 PSUs, B = 500)

| Covariate | NB2 β (Cluster SE) | Logit γ (Cluster SE) | ZTNB2 β₊ (Cluster SE) | Hurdle Ext. AME | Hurdle Int. AME | Combined AME [95% Rao-Wu CI] |
|---|---:|---:|---:|---:|---:|---:|
| Intercept | +1.698 (0.049) | +0.936 (0.060) | +1.538 (0.061) | +1.206 | +9.955 | **+11.161** [+10.034, +12.217] |
| Public Insurance Only (vs Private) | -0.093 (0.050) | -0.377 (0.080) | -0.027 (0.052) | -0.486 | -0.172 | **-0.658** [-1.341, +0.007] |
| Uninsured (vs Private) | -1.418 (0.168) | -1.767 (0.102) | -0.769 (0.216) | -2.277 | -4.981 | **-7.259** [-10.520, -4.945] |
| Age (decades, centered at 50) | +0.142 (0.012) | +0.313 (0.019) | +0.100 (0.013) | +0.403 | +0.645 | **+1.048** [+0.902, +1.219] |
| Age Squared (decades²) | -0.000 (0.006) | +0.049 (0.009) | +0.002 (0.007) | +0.063 | +0.016 | **+0.078** [-0.007, +0.169] |
| Female | +0.508 (0.037) | +0.711 (0.054) | +0.419 (0.039) | +0.916 | +2.713 | **+3.629** [+3.080, +4.226] |
| Poor / Near-Poor (<125% FPL) | -0.364 (0.070) | -0.527 (0.098) | -0.295 (0.071) | -0.679 | -1.913 | **-2.592** [-3.589, -1.615] |
| Low / Middle Income (125–399% FPL) | -0.307 (0.047) | -0.542 (0.067) | -0.221 (0.050) | -0.699 | -1.430 | **-2.128** [-2.766, -1.419] |
| Perceived Health: Good (vs Exc/VG) | +0.225 (0.042) | +0.226 (0.058) | +0.239 (0.046) | +0.291 | +1.547 | **+1.838** [+1.197, +2.513] |
| Perceived Health: Fair/Poor (vs Exc/VG) | +0.665 (0.053) | +0.671 (0.094) | +0.636 (0.055) | +0.864 | +4.119 | **+4.983** [+4.247, +5.797] |
| Chronic Condition (HTN / Diabetes / Asthma) | +0.299 (0.041) | +0.732 (0.060) | +0.168 (0.044) | +0.943 | +1.085 | **+2.028** [+1.440, +2.578] |
| Census Region: South | -0.168 (0.052) | -0.185 (0.075) | -0.146 (0.050) | -0.238 | -0.943 | **-1.182** [-1.870, -0.520] |

### Full Estimates: Emergency Room Visits (`ERTOT24`, N = 14,908, 264 PSUs, B = 500)

| Covariate | NB2 β (Cluster SE) | Logit γ (Cluster SE) | ZTNB2 β₊ (Cluster SE) | Hurdle Ext. AME | Hurdle Int. AME | Combined AME [95% Rao-Wu CI] |
|---|---:|---:|---:|---:|---:|---:|
| Intercept | -2.687 (0.079) | -2.854 (0.083) | -3.265 (1.279) | -0.463 | -0.197 | **-0.661** [-1.009, -0.572] |
| Public Insurance Only (vs Private) | +0.234 (0.065) | +0.244 (0.068) | +0.127 (0.114) | +0.040 | +0.008 | **+0.047** [+0.023, +0.074] |
| Uninsured (vs Private) | -0.587 (0.144) | -0.480 (0.156) | -1.041 (0.417) | -0.078 | -0.063 | **-0.141** [-0.221, -0.079] |
| Age (decades, centered at 50) | +0.036 (0.015) | +0.037 (0.017) | +0.020 (0.031) | +0.006 | +0.001 | **+0.007** [+0.002, +0.014] |
| Age Squared (decades²) | +0.032 (0.008) | +0.040 (0.009) | -0.003 (0.016) | +0.007 | -0.000 | **+0.006** [+0.003, +0.010] |
| Female | +0.229 (0.053) | +0.259 (0.055) | +0.061 (0.103) | +0.042 | +0.004 | **+0.046** [+0.024, +0.067] |
| Poor / Near-Poor (<125% FPL) | +0.220 (0.086) | +0.203 (0.087) | +0.155 (0.173) | +0.033 | +0.009 | **+0.042** [+0.009, +0.075] |
| Low / Middle Income (125–399% FPL) | +0.151 (0.067) | +0.151 (0.069) | +0.097 (0.124) | +0.025 | +0.006 | **+0.030** [+0.001, +0.056] |
| Perceived Health: Good (vs Exc/VG) | +0.422 (0.070) | +0.430 (0.074) | +0.235 (0.143) | +0.070 | +0.014 | **+0.084** [+0.055, +0.113] |
| Perceived Health: Fair/Poor (vs Exc/VG) | +1.323 (0.068) | +1.286 (0.072) | +1.080 (0.132) | +0.209 | +0.065 | **+0.274** [+0.242, +0.305] |
| Chronic Condition (HTN / Diabetes / Asthma) | +0.485 (0.066) | +0.486 (0.069) | +0.336 (0.125) | +0.079 | +0.020 | **+0.099** [+0.070, +0.127] |
| Census Region: South | +0.019 (0.061) | +0.036 (0.064) | -0.057 (0.105) | +0.006 | -0.003 | **+0.002** [-0.023, +0.025] |

---

## Verification, Accuracy & Security Receipts

All gates are verified end-to-end by `bash scripts/verify.sh` (backed by [`tests/test_nbhurdle.py`](tests/test_nbhurdle.py) and [`data/audit_receipts.json`](data/audit_receipts.json)):

| Gate | Requirement | Verified Measurement |
|---|---|---|
| **Binary Footprint & Purity** | `<= 65,536 B`, 0 libc/libm imports, valid `codesign -vvv` | **`33,168 B`** (`4,929` insns), `nm -u` empty (`rc=0`), valid signature |
| **Full `otool -tvj` Disassembly Audit** | 0 `x18`/`w18`, 0 SP/XZR/WZR misuse, genuine NEON `.2d` | **`708` NEON `.2d` ops** (`193` `fmla.2d`, `126` `LDP`/`STP Q`), 0 defects |
| **Transcendental ULP (Shipped Binary)** | Direct `mode=2` probe on `6,532` pts incl. subnormals | **`exp_2d`: max `2` ULP** (subnormal `1` ULP); **`ln_2d`: max `2` ULP** (subnormal `0` ULP) |
| **Class A Exactness (Fixed $\beta, \alpha$)** | `< 1e-12` relative diff vs SciPy `gammaln`/`digamma` | `OBTOTV24`: **`5.42e-15`** · `ERTOT24`: **`5.91e-15`** |
| **Class B Exactness (Converged MLE/SE/AME)** | `< 1e-9` vs Python/SciPy oracle & `statsmodels` | `OBTOTV24`: **`1.95e-14`** (boot SE `3.66e-15`) · `ERTOT24`: **`5.86e-13`** |
| **Hardened I/O & Exit Codes** | Private anon copy, finiteness `0x7FF`, no-`O_TRUNC` aliasing check | Exact exit codes `2..6` verified across all 3 binaries (direct + symlink alias preserves input SHA-256) |

**Binary SHA-256 Receipts (`data/benchmark_results.json`):**
- `dist/nbhurdle_arm64`: `e543edeb06078aa1fb8d92b2babab183cb8010e844b49845b9f944d0039d297d`
- `baselines/c/nbhurdle_c_simd`: `5745356603dbaa84d1df6560aa7171555382327cb6dbe5f899efe011f59fbd0e`
- `baselines/c/nbhurdle_c`: `c0c7e376fc637e897a836a9e728849f55e0e19159f489c09b025c825e588e26c`
- `data/raw/h256dta.zip`: `81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5`

---

## Scope, Limitations & Where We Lose

1. **Associational Cross-Sectional Estimates, Not Causal RCTs:** MEPS 2024 `HC-256` is a nationally representative cross-sectional household survey. Insurance coverage (`public_only`, `uninsured`) is endogenous to health status, income, and employment; unlike randomized lottery designs such as the Oregon Health Insurance Experiment, the estimated AMEs represent **population-weighted conditional utilization associations**, not causal treatment effects of expanding coverage.
2. **Hurdle-NB2 vs. Zero-Inflated NB2 (ZINB):** We adopt the Cragg/Mullahy two-part Logit–ZTNB2 hurdle specification rather than ZINB because Hurdle cleanly partitions observable zero vs. positive utilization with separable, globally identified log-likelihoods. ZINB attributes zeros to a latent mixture of structural non-users and NB2 sampling zeros, which is frequently weakly identified without credible exclusion restrictions.
3. **Dispersion Boundary ($\alpha \to 0$) and Sparse Positive Tails:** On equidispersed or underdispersed counts, the NB2 dispersion parameter approaches the boundary $\alpha \to 0^+$ ($\ln \alpha \to -\infty$). Our damped Newton solver detects $\ln \alpha \le -16$ with non-positive score, sets `alpha_boundary`, freezes $\ln \alpha$, and solves the Poisson-limit $\beta$ subproblem cleanly. Conversely, on sparse truncated tails (such as `ERTOT24` where 82% of positive observations equal 1), occasional bootstrap draws push $\ln \alpha_+$ toward the upper cap (`8.0`), where the same boundary freeze ensures clean convergence (`500/500`).
4. **Where We Lose:**
   - **Single-core vs. multi-core bootstrap:** Our raw ARM64 binary runs single-threaded; a 10-core `pthread`/GCD parallel C implementation distributing the 500 independent bootstrap replicates across all performance cores would outrun a single-core kernel by ~4–6×.
   - **Portability & maintenance:** `dist/nbhurdle_arm64` targets Apple Silicon (ARM64 macOS Darwin syscalls) exclusively; the matched C baselines (`baselines/c/nbhurdle_c.c` with `#if defined(__aarch64__)` guards) are portable across architectures and dramatically easier to maintain.
   - **Continuous partial-derivative AMEs:** The binary kernel computes exact analytical partial-derivative AMEs $\partial E[Y|X]/\partial x_k$ for all covariates (standard `margins, dydx(*)` convention); for binary indicators (`uninsured`, `public_only`), discrete finite-difference counterfactual contrasts $E[Y|x_k=1]-E[Y|x_k=0]$ can differ slightly from the tangent approximation.

---

## Reproducibility

```bash
# 1. Verify pinned MEPS 2024 HC-256 manifest (read-only default; use --refresh to re-download)
python3 scripts/fetch_data.py --verify

# 2. Run the full build + C baseline compile + 6-gate hardened audit + hygiene check
bash scripts/verify.sh

# 3. Re-run interleaved benchmarks & regenerate chart/banner/README
python3 scripts/benchmark.py
python3 scripts/generate_assets.py
python3 scripts/generate_readme.py
```

## License

MIT License — see [`LICENSE`](LICENSE).
