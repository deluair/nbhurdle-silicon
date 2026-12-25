<p align="center">
  <img src="assets/header.jpg" alt="nbhurdle-silicon header banner" width="100%" />
</p>

# nbhurdle-silicon

**Raw Apple Silicon ARM64+NEON Negative Binomial (NB2) & Logit–Zero-Truncated-NB2 Hurdle Engine for Healthcare Utilization Count Data**

A standalone **33,168-byte** (`32.4 KiB`) raw Python-emitted AArch64+NEON Mach-O executable (`dist/nbhurdle_arm64`) with **0 imported symbols (`nm -u` empty; links `/usr/lib/libSystem.B.dylib` only as required by Darwin `dyld` and invokes Darwin ARM64 syscalls directly via `SVC #0x80`)**. Estimates survey-weighted **Poisson**, **NB2 (`Stata nbreg`)**, and **Two-Part Logit–ZTNB2 Hurdle (`R pscl::hurdle`)** count models with **stratified within-stratum centered Taylor-linearization PSU sandwich SEs**, **exact discrete counterfactual contrasts (`E[Y|d=1] - E[Y|d=0]`) for binary/factor covariates**, **chain-rule combined Age derivatives**, **descriptive cluster-robust Vuong comparisons**, and **B = 500 stratified-cluster Rao–Wu bootstrap refits** on the real **AHRQ MEPS 2024 Full-Year Consolidated PUF (`HC-256`)**.

---

## Performance Summary (Apple M5 Max, macOS 27.3.1)

Every native engine runs the **exact same algorithm, input binary (`NBH1`), pre-allocated workspace outside the timer, and `CNTVCT_EL0` compute-timer boundaries** (Poisson MLE + NB2 MLE + Binary Logit MLE + ZTNB2 MLE + 3× stratified PSU Taylor SEs + exact discrete contrasts + cluster Vuong + **B = 500 Rao–Wu stratified-cluster bootstrap refits** on `N = 14,908`, `K = 12`, `G = 264` PSUs across `S = 105` strata). Native timings are medians over **4 balanced Latin-square interleaved repetitions** after 1 warmup (`CNTFRQ_EL0 = 1,000,000,000 Hz`). Python/SciPy runs in an isolated subprocess with BLAS threads pinned to 1 (`OPENBLAS_NUM_THREADS=1`, `VECLIB_MAXIMUM_THREADS=1`, `n = 1` warmed).

<p align="center">
  <img src="assets/nbhurdle_benchmark.png" alt="Linear Benchmark and MEPS 2024 Exact Discrete Contrasts" width="100%" />
</p>

### Fair Matched Timing Receipts (Native: Median of 4 Balanced Interleaved Reps; Python: `n = 1` Warmed, 1-Thread BLAS)

| Outcome (`MEPS 2024 HC-256`) | ARM64+NEON (`32.4 KiB`, 0 imports) | Matched NEON-C (`-O3 -mcpu=native`) | Auto-Vec C (`-O3 -mcpu=native`) | Scalar-C (`-O3 -fno-vec`) | Python / SciPy (`n=1` warmed) | ARM64 vs Matched NEON-C | ARM64 vs Auto-Vec C | ARM64 vs Scalar-C | ARM64 vs Python |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **Office Visits (`OBTOTV24`)** | **2,066.6 ms** *(wall 2,071.9 ms)* | 2,045.1 ms | 7,068.1 ms | 9,811.7 ms | 14,365.0 ms *(500/500 ok, 0 capped)* | **0.99×** | **3.42×** | **4.75×** | **7.0×** |
| **ER Visits (`ERTOT24`)** | **1,862.2 ms** *(wall 1,868.9 ms)* | 1,833.3 ms | 5,993.1 ms | 8,355.4 ms | 10,898.7 ms *(500/500 ok, 69 capped)* | **0.98×** | **3.22×** | **4.49×** | **5.9×** |

### Shared High-Throughput Architecture (1:1 Parity Between Raw ARM64 and Matched NEON-C)
When `baselines/c/nbhurdle_c_simd.c` implements the **exact same** optimizations as `dist/nbhurdle_arm64` (zero artificial handicap), the hand-emitted `32.4 KiB` zero-import Mach-O executable and `-O3 -mcpu=native` Clang NEON-C achieve virtual **1:1 throughput parity (`0.99×` office, `0.98×` ER)** while outrunning Clang auto-vectorized scalar C by **3.42× / 3.22×** and unvectorized Scalar-C by **4.75× / 4.49×**:
1. **Zero-Gamma Integer-Count Prefix Tables (`A0 - lfact`, `A1`, `A2`) + O(1) Stirling Fallback:** For integer counts $y_i \le 4096$, NB2 gamma ratios collapse to finite L1-resident sums $\sum_{j=0}^{y_i-1} \ln(1+\alpha j) - \ln(y_i!)$; for $y_i > 4096$ (up to $10^7$), Poisson uses an exact $O(1)$ Stirling series (0 ULP vs `scipy.special.gammaln`) and NB2/ZTNB2 use cancellation-free $\sum \ln((1+\alpha j)/(j+1))$.
2. **16-Accumulator `4×4` Register-Blocked Symmetric Gram Kernel (`gram_4x4_neon`):** Computes $X^T \operatorname{diag}(h) X$ in `4×4` tiles (`2×`-unrolled streaming), reducing Hessian passes from $K(K+1)/2 = 78$ to **6 tile passes**.
3. **4-Wide Interleaved `exp_4d` & `log1p_4d`:** Processes 4 FP64 lanes in lockstep through degree-13 (`exp`) and odd-power $z^{19}$ ($z=(m-1)/(m+1)$ with 9 correction terms for `ln`) Estrin trees, plus single-pass 8-double `compute_eta` and fused 4-column `dot4_cols`.

---

## Empirical Application: Real AHRQ MEPS 2024 Healthcare Utilization (`HC-256`)

All data come directly from the official **AHRQ Medical Expenditure Panel Survey (MEPS) 2024 Full-Year Consolidated Data File (`HC-256`)**, pinned by SHA-256 in [`data/manifest.json`](data/manifest.json) (subject to the [AHRQ HC-256 Data Use Agreement, Section A](https://meps.ahrq.gov/data_stats/download_data/pufs/h256/h256doc.shtml)):
- **Complete Sample Flow:** `19,140` raw MEPS 2024 persons $\to$ `-3,811` under age 18 (`AGE24X < 18`; note `AGE24X` is top-coded at `85`) $\to$ `-354` zero/non-positive survey weight (`PERWT24F <= 0`) $\to$ `-67` `RTHLTH53` reserve codes (`-1`: 48, `-8`: 14, `-7`: 5; representing `1.08M` U.S. adults with weighted mean `0.575` ER visits/yr vs `0.211` in the kept sample) $\to$ `0` `REGION24` exclusions $\to$ **`N = 14,908`** positive-weight complete-case adults across **`105` variance strata (`VARSTR`)**, **`264` PSUs (`VARSTR × VARPSU`)**, and **`8,944` dwelling units (`DUID`)**, with Kish effective sample size **`N_eff ≈ 10,560`** before PSU clustering.
- **Chronic-Condition Reserve-Code Audit & Sensitivity:** Among the `14,908` retained adults, `101` have a negative reserve code on at least one of `HIBPDX` (99), `DIABDX_M18` (4), or `ASTHDX` (6), and **`82`** have a reserve code with no recorded `"yes"`. We explicitly define `chronic_dx` as **"any recorded yes (`== 1`) on HTN, Diabetes, or Asthma"** (rather than silently treating missing responses as disease-free) and verify complete-case sensitivity excluding all `82` ambiguous adults (`N = 14,826`): office uninsured contrast moves from `-5.503` to `-5.528`, fair/poor health from `+5.741` to `+5.775`, and chronic diagnosis from `+2.042` to `+2.043`; ER uninsured stays `-0.090` (`-0.090`) and fair/poor health moves from `+0.360` to `+0.361`.
- **Office-Based Provider Visits (`OBTOTV24`):** Weighted mean `7.811` visits/year, weighted variance `189.76` (**24.3× overdispersion**), `25.57%` weighted zeros, max `216`.
- **Emergency Room Visits (`ERTOT24`):** Weighted mean `0.211` visits/year, weighted variance `0.423` (**2.00× overdispersion**), `85.53%` weighted zeros, **`70.7%` unweighted (`72.9%` weighted)** of positive observations (`n = 2,390`) equal 1, max `22`.

### Model Comparison: Poisson vs. NB2 vs. Hurdle-NB2 (Normalized Pseudo-Likelihood & Design-Based Diagnostics)

| Outcome | Model | Params ($k$) | Weighted Pseudo-LL | Pseudo-AIC | Pseudo-BIC ($N$) | Kish-BIC ($N_{\text{eff}}=10,560$) | Dispersion $\hat{\alpha}$ | Descriptive Cluster-Vuong $Z$ (Raw / BIC / Kish-BIC) |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`OBTOTV24`** | Poisson | 12 | -111,726.39 | 223,476.79 | 223,568.11 | — | — | — |
| **`OBTOTV24`** | NB2 | 13 | -42,871.11 | 85,768.22 | 85,867.15 | 85,862.66 | 1.8651 | — |
| **`OBTOTV24`** | **Hurdle-NB2 (Logit + ZTNB2)** | 25 | **-42,246.17** | **84,542.34** | **84,732.59** | **84,723.96** | 2.8337 | **+10.44** / **+9.47** / **+9.51** |
| **`ERTOT24`** | Poisson | 12 | -8,049.60 | 16,123.20 | 16,214.52 | — | — | — |
| **`ERTOT24`** | NB2 | 13 | -7,542.24 | 15,110.47 | **15,209.40** | **15,204.91** | 2.0278 | — |
| **`ERTOT24`** | **Hurdle-NB2 (Logit + ZTNB2)** | 25 | **-7,515.92** | **15,081.83** | 15,272.08 | 15,263.45 | 10.0583* | +2.69 / -3.20 / -2.99 *(inconclusive)* |

*Note on Model Selection & Overlapping Caveat:* Weights are normalized ($\sum w_i = N$), so AIC/BIC are survey-weighted pseudo-likelihood criteria (we also report Kish-adjusted BIC using $N_{\text{eff}} = 10,560$ before clustering). Because NB2 and Logit–ZTNB2 **overlap** at $\alpha = 1$ (where NB2's $P(Y>0) = \mu/(1+\mu)$ is exact logit), standard normal Vuong p-values require a variance distinguishability pre-test (Shi 2015; cf. Wilson 2015 by analogy from zero-inflated tests). On `OBTOTV24`, the log-likelihood gain is large ($\Delta\text{LL} = +624.94$, cluster SD `59.89`, $\hat{\omega}^2 = 0.1142$, $\Delta\text{AIC} = -1,225.9$, $\Delta\text{BIC} = -1,134.6$, $\Delta\text{BIC}_{\text{Kish}} = -1,138.7$), favoring Hurdle-NB2. On **`ERTOT24`, model selection is inconclusive**: the gain is small ($\Delta\text{LL} = +26.32$, cluster SD `9.78`, $\hat{\omega}^2 = 0.0047$), AIC leans toward Hurdle (`-28.6`), while both standard BIC (`+62.7`, $Z = -3.20$) and Kish-BIC (`+58.5`, $Z = -2.99$) flip sign in favor of NB2.

**Key Observational Health-Economics Associations:**
1. **Uninsurance is associated with lower office-based utilization on both margins:** Compared with private insurance (setting other insurance indicators to 0), being uninsured is associated with **`-5.50` office visits/year** (95% Rao–Wu CI `[-6.50, -4.49]`, symmetric split `-2.40` extensive and `-3.10` intensive) and **`-0.090` ER visits/year** (95% CI `[-0.120, -0.056]`).
2. **Fair/poor health has opposite margin dominance across care settings:** Fair/poor perceived health (vs. excellent/very good) is associated with **`+5.74` office visits/year** (`83.5%` on the **intensive** margin: `+4.80` vs `+0.95` extensive), whereas for ER visits it is associated with **`+0.360` visits/year** with **`75.4%` on the extensive margin** (`+0.271` extensive vs `+0.089` intensive).
3. **Demographic and morbidity associations:** Female sex is associated with `+3.57` office visits/yr and `+0.045` ER visits/yr — larger on office visits than any recorded chronic diagnosis (`+2.04` office; `+0.097` ER). Combining `Age` and `Age²` via the chain rule yields **`+1.004` office visits per decade** (`+0.0107` ER visits per decade).

### Full Estimates: Office-Based Visits (`OBTOTV24`, N = 14,908, 264 PSUs, B = 500, 0/500 ZTNB2 Boundary-Capped)

| Covariate | NB2 β (Strat. SE) | Logit γ (Strat. SE) | ZTNB2 β₊ (Strat. SE) | Ext. Share | Int. Share | Discrete / Chain-Rule Contrast [95% Rao-Wu CI] |
|---|---:|---:|---:|---:|---:|---:|
| Intercept | +1.698 (0.044) | +0.936 (0.055) | +1.538 (0.061) | — | — | — *(omitted / combined)* |
| Public Insurance Only (vs Private) | -0.093 (0.050) | -0.377 (0.083) | -0.027 (0.050) | -0.521 | -0.175 | **-0.696** [-1.375, -0.014] |
| Uninsured (vs Private) | -1.418 (0.167) | -1.767 (0.103) | -0.769 (0.225) | -2.405 | -3.098 | **-5.503** [-6.496, -4.490] |
| Age (per decade, chain-rule incl. Age²) | +0.142 (0.011) | +0.313 (0.019) | +0.100 (0.013) | +0.342 | +0.662 | **+1.004** [+0.860, +1.165] |
| Age Squared (decades², combined into Age) | -0.000 (0.006) | +0.049 (0.010) | +0.002 (0.007) | — | — | — *(omitted / combined)* |
| Female (vs Male) | +0.508 (0.038) | +0.711 (0.052) | +0.419 (0.039) | +0.946 | +2.622 | **+3.568** [+3.043, +4.129] |
| Poor / Near-Poor (<125% FPL vs High Inc) | -0.364 (0.072) | -0.527 (0.096) | -0.295 (0.073) | -0.676 | -1.868 | **-2.544** [-3.429, -1.631] |
| Low / Middle Income (125–399% FPL vs High Inc) | -0.307 (0.048) | -0.542 (0.068) | -0.221 (0.051) | -0.717 | -1.441 | **-2.158** [-2.804, -1.441] |
| Perceived Health: Good (vs Exc/VG) | +0.225 (0.044) | +0.226 (0.058) | +0.239 (0.048) | +0.293 | +1.434 | **+1.727** [+1.109, +2.377] |
| Perceived Health: Fair/Poor (vs Exc/VG) | +0.665 (0.051) | +0.671 (0.097) | +0.636 (0.054) | +0.946 | +4.795 | **+5.741** [+4.680, +6.850] |
| Any Recorded Chronic Dx (HTN / Diabetes / Asthma) | +0.299 (0.040) | +0.732 (0.056) | +0.168 (0.041) | +0.960 | +1.082 | **+2.042** [+1.449, +2.591] |
| Census Region: South (vs Non-South) | -0.168 (0.050) | -0.185 (0.074) | -0.146 (0.047) | -0.238 | -0.922 | **-1.161** [-1.820, -0.519] |

### Full Estimates: Emergency Room Visits (`ERTOT24`, N = 14,908, 264 PSUs, B = 500, 69/500 ZTNB2 Boundary-Capped)

| Covariate | NB2 β (Strat. SE) | Logit γ (Strat. SE) | ZTNB2 β₊ (Strat. SE) | Ext. Share | Int. Share | Discrete / Chain-Rule Contrast [95% Rao-Wu CI] |
|---|---:|---:|---:|---:|---:|---:|
| Intercept | -2.687 (0.082) | -2.854 (0.081) | -3.265 (unidentified*) | — | — | — *(omitted / combined)* |
| Public Insurance Only (vs Private) | +0.234 (0.067) | +0.244 (0.068) | +0.127 (0.111) | +0.042 | +0.008 | **+0.050** [+0.024, +0.079] |
| Uninsured (vs Private) | -0.587 (0.141) | -0.480 (0.148) | -1.041 (0.402) | -0.059 | -0.031 | **-0.090** [-0.120, -0.056] |
| Age (per decade, chain-rule incl. Age²) | +0.036 (0.014) | +0.037 (0.015) | +0.020 (0.031) | +0.010 | +0.001 | **+0.011** [+0.003, +0.018] |
| Age Squared (decades², combined into Age) | +0.032 (0.008) | +0.040 (0.009) | -0.003 (0.016) | — | — | — *(omitted / combined)* |
| Female (vs Male) | +0.229 (0.054) | +0.259 (0.055) | +0.061 (0.100) | +0.042 | +0.004 | **+0.045** [+0.024, +0.066] |
| Poor / Near-Poor (<125% FPL vs High Inc) | +0.220 (0.089) | +0.203 (0.089) | +0.155 (0.172) | +0.033 | +0.009 | **+0.043** [+0.009, +0.077] |
| Low / Middle Income (125–399% FPL vs High Inc) | +0.151 (0.070) | +0.151 (0.071) | +0.097 (0.123) | +0.024 | +0.006 | **+0.030** [+0.001, +0.055] |
| Perceived Health: Good (vs Exc/VG) | +0.422 (0.070) | +0.430 (0.075) | +0.235 (0.136) | +0.059 | +0.008 | **+0.068** [+0.045, +0.091] |
| Perceived Health: Fair/Poor (vs Exc/VG) | +1.323 (0.065) | +1.286 (0.073) | +1.080 (0.135) | +0.271 | +0.089 | **+0.360** [+0.312, +0.412] |
| Any Recorded Chronic Dx (HTN / Diabetes / Asthma) | +0.485 (0.066) | +0.486 (0.069) | +0.336 (0.128) | +0.078 | +0.019 | **+0.097** [+0.069, +0.122] |
| Census Region: South (vs Non-South) | +0.019 (0.059) | +0.036 (0.063) | -0.057 (0.112) | +0.006 | -0.003 | **+0.002** [-0.022, +0.025] |

> **\*ER ZTNB2 Dispersion & Intercept Non-Identification Disclosure (`ERTOT24`):** Because `70.7%` unweighted (`72.9%` weighted) of positive ER observations equal 1, the ZTNB2 profile log-likelihood is nearly flat as $\alpha_+ \to \infty$: **`LL = -1839.25`** at $\hat{\alpha}_+ = 10.06$ ($\ln \alpha_+ = 2.31$) vs. **`LL = -1839.65`** at the solver cap $\ln \alpha_+ = 8.0$ ($\alpha_+ \approx 2981$) vs. **`LL = -1839.65`** at $\ln \alpha_+ = 16.0$ ($\alpha_+ \approx 8.89\times 10^6$), a likelihood ratio of only **`LR = 0.81`** with no finite upper confidence bound. Across the `B = 500` Rao–Wu draws (using the unified `[-18, 8]` dispersion cap across all 4 engines), exactly **`69/500` (13.8%)** ER draws hit the upper cap $\ln \alpha_+ = 8.0$ with positive outward score. Consequently, we **withhold unidentifiable SEs and CIs for ER $\ln \alpha_+$ and `intercept_+`** (whose bootstrap spread is set by the cap); slope AME SEs are insensitive to the cap (agreeing within `~0.0002` against an uncapped oracle).

---

## Verification, Accuracy & Security Receipts

All checks are run read-only (zero mutation of tracked files) by `bash scripts/verify.sh` (backed by [`tests/test_nbhurdle.py`](tests/test_nbhurdle.py) and [`data/audit_receipts.json`](data/audit_receipts.json)):

| Gate | Requirement | Verified Measurement |
|---|---|---|
| **Binary Footprint & Purity** | `<= 65,536 B`, 0 imported symbols (`nm -u` empty), valid `codesign -vvv`, aligned `__const` | **`33,168 B`** (`6,387` insns), `nm -u` empty, valid ad hoc signature, `__const` aligned `2^4` |
| **Full `otool -tvj` Disassembly Audit** | Contiguous decode, 0 `x18`/`w18`, 0 SP/XZR misuse, genuine NEON `.2d` | **`1124` NEON `.2d` mnemonics** (`230` `fmla.2d`, `245` `LDP`/`STP Q`), 0 defects |
| **Transcendental ULP (Shipped Binary)** | Direct `mode=2` probe on `6,536` pts incl. subnormals & `709.782712893384` | **`exp_2d`: max `2` ULP** (subnormal `1`, finite at `709.782712893384`); **`ln_2d`: max `2` ULP** (subnormal `0`) |
| **Class A Exactness (Fixed $\beta, \alpha$)** | `< 1e-12` relative diff vs SciPy `gammaln`/`digamma` (all 3 native engines) | `OBTOTV24`: **`1.27e-15`** · `ERTOT24`: **`8.59e-16`** |
| **Class B Exactness (Converged MLE/SE/AME/Boot)** | **`< 1e-9`** vs Python/SciPy oracle, Matched NEON-C & `statsmodels` (both outcomes) | `OBTOTV24`: MLE/SE/AME **`2.11e-13`**, boot SE vs NEON-C **`9.77e-15`**, vs Oracle **`1.07e-14`** · `ERTOT24`: MLE/SE/AME **`1.32e-12`**, boot SE vs NEON-C **`9.46e-10`**, vs Oracle **`9.80e-10`** |
| **Large-Count Full Mode (`y = 4096..1e7`)** | Exact `ll_pois` parity `< 1e-12` across ARM64, NEON-C, Scalar-C, 0 `SIGSEGV` | Worst rel err across `y ∈ {4096, 4097, 20000, 1e6, 1e7}`: **`4.24e-14`** |
| **Degenerate Designs, Alignment & Hardened I/O** | `NaN` on `G<2`/singletons/`B<2`, `-fsanitize=alignment` on odd `N+G`, atomic output, exit codes `2..7` | All degenerate `NaN`, alignment sanitizer, reserved-flag, and aliasing checks PASSED on all 3 native engines |

**Binary & Data SHA-256 Receipts (`data/benchmark_results.json` & `data/manifest.json`):**
- `dist/nbhurdle_arm64`: `b6ec85a6ede7e9856075b84d0bbeb0164356b2d9c15c37770916e08d3f12506e`
- `data/raw/h256dta.zip`: `81a14caebc57fe3eb71b0e47bea7c113091d756e09c4c1b95c74e309da78aca5`
- `data/processed/meps24_obtotv.bin`: `ec4ae756cf2c23134ba72f33f18bb50d0b038676e12dc769d2b432d222accae7`
- `data/processed/meps24_ertot.bin`: `f8f48b5fcd8ece565387b7c40607883f57550f46ac366290fb428f8159f73954`

*(Local C binaries `baselines/c/nbhurdle_c*` are gitignored and compiled fresh by `verify.sh`; their digests depend on the host Clang build.)*

---

## Scope, Limitations & Where We Lose

1. **Observational Cross-Sectional Associations, Not Causal Effects:** MEPS 2024 `HC-256` is a cross-sectional household survey. Insurance coverage (`public_only`, `uninsured`) is endogenous to health status, income, and employment; the reported discrete contrasts represent **population-weighted conditional utilization associations**, not causal treatment effects. No exposure offset is fitted (annual visit totals record observed utilization over the survey year).
2. **Stratified vs. Unstratified PSU Variance Estimation:** All native engines and the Python oracle compute **within-stratum centered Taylor-linearization PSU sandwich SEs** using `VARSTR` and `VARPSU` (matching AHRQ HC-256 guidance). Relative to unstratified Liang–Zeger PSU SEs, stratified SE ratios span `0.90–1.05` (`OBTOTV24`) and `0.92–1.07` (`ERTOT24`) across NB2 and Logit. On degenerate designs (`G < 2`, all-singleton strata, or `< 2` converged bootstrap draws), uncertainty outputs are explicitly returned as `NaN` (with bit 6 of `status_flags` marking singleton strata).
3. **Dispersion Boundaries ($\alpha \to 0^+$ and $\alpha_+ \to \infty$):** On underdispersed counts, $\ln \alpha$ freezes at $\le -16$ with non-positive score (Poisson limit). On sparse positive tails such as `ERTOT24`, $\ln \alpha_+$ is weakly identified upward (profile LR `= 0.81`, `69/500` bootstrap draws hitting the `8.0` cap); SEs for ER $\ln \alpha_+$ and `intercept_+` are withheld rather than reporting cap-induced intervals.
4. **Where We Lose:**
   - **Single-core vs. multi-core bootstrap:** `dist/nbhurdle_arm64` runs single-threaded; distributing the 500 independent bootstrap draws across multiple performance cores in C (`pthread`/GCD) would outrun any single-core engine proportionally to core count.
   - **Portability & maintenance:** `dist/nbhurdle_arm64` targets Apple Silicon macOS (Darwin ARM64 syscalls) exclusively; `baselines/c/nbhurdle_c_simd.c` matches its speed within `1.0%` while remaining portable C with `#if defined(__aarch64__)` guards.

---

## Reproducibility

```bash
# Requires Python >= 3.10 with numpy, scipy, pandas, statsmodels, matplotlib, pillow, pytest (and macOS Clang on Apple Silicon)

# 1. Verify pinned MEPS 2024 HC-256 manifest (read-only default; --refresh rebuilds from archive)
python3 scripts/fetch_data.py --verify

# 2. Run read-only verification suite (never mutates tracked receipts, README, or charts!)
bash scripts/verify.sh
pytest

# 3. Re-run interleaved benchmarks & regenerate audit receipt, charts, and README
python3 scripts/benchmark.py
python3 tests/test_nbhurdle.py --write-receipt
python3 scripts/generate_assets.py
python3 scripts/generate_readme.py
```

---

## Pure ARM64+NEON vs. Rust / C (LLVM): Does It Make Sense Here?

> **Empirical Verdict (nbhurdle-silicon):** **No for general production (`0.99×`, statistical tie vs matched NEON-C / LLVM) — Rust / C with explicit NEON intrinsics is the pragmatic choice.** Textbook case study: before matching C, ARM64 looked 2.46× faster; once 4×4 Gram + 4-wide exp/log1p were ported 1:1 to NEON-C, they tied at `0.99×` (2,066.6 vs 2,045.1 ms) while both beat Auto-Vec C 3.42×! Virtually all of the speedup over scalar C (`4.75×`) and high-level runtimes comes from algorithmic design and 128-bit NEON vectorization — both equally achievable in Rust (`std::arch::aarch64`) or C (`<arm_neon.h>`) with cross-platform portability and compile-time safety. Raw ARM64+NEON's distinct value here is the `33,168 B` zero-libc Mach-O footprint and direct instruction-level auditability.

| Comparison Dimension | Raw ARM64+NEON (this binary) | Matched NEON-C / LLVM (`-O3 -mcpu=native`) | Scalar-C (`-O3` no-vec) | High-Level Baseline |
| :--- | :--- | :--- | :--- | :--- |
| **Primary Workload** (`AHRQ MEPS 2024 NB2 + Hurdle-NB2 + B=500 Rao-Wu (1,504 MLEs)`) | **`2,066.6 ms`** (`1.00×`) | `2,045.1 ms` (**`0.99×`**) | `9,811.7 ms` (`4.75×`) | 14,365.0 ms (`7.0×` vs Python/SciPy (3.42× Auto-Vec C)) |
| **Binary Footprint & Imports** | **`33,168 B`**, `1124` NEON `.2d` + `245` Q-pair ops, **`0` libc/libm imports** | `84,832 B` (`clang`/LLVM; same backend as `rustc`) | ~`68 KiB` (`libm`) | Runtime + packages (`100+ MiB`) |
| **Portability, Safety & Multi-Core** | macOS Apple Silicon only; manual ABI/register/bounds audit; single-core | Cross-platform (`arm64`/`x86_64`), memory-safe in Rust, trivial `rayon`/`pthread` | Cross-platform; compiler-checked | Cross-platform; rapid prototyping |

*Cross-suite context (66 dual-audited Apple Silicon repos, `n = 62` algorithm-matched NEON-C baselines):* median raw ARM64+NEON vs. matched LLVM NEON-C is **`1.005×`** (IQR `[0.925×, 1.113×]`, geomean `1.025×`; `9` clear wins `>= 1.20×`, `10` modest wins `1.10×–1.19×`, `23` ties `0.95×–1.09×`, `20` LLVM wins `< 0.95×`). Across the program, **85%–95% of the speedup over Python/Stata/SciPy comes from leaving interpreted runtimes, redesigning algorithms, and writing explicit 128-bit NEON vectorization** — all of which Rust or C captures with full portability; pure raw ARM64 machine code pays off selectively in tight register-pressure, bitmask, or branchless sequential microkernels.

---

## Complete 66/66 Apple M5 Max Census Receipt (Dec 25, 2026)

| Field | Value |
| :--- | :--- |
| **Host / Compiler** | `Apple M5 Max` (`18` cores, macOS `27.3.1`), `Apple clang version 21.0.0 (clang-2100.3.34.2)`, `CNTVCT_EL0` (`1,000,000,000 Hz`) |
| **`arm64_ms`** | **`2066.630 ms`** (`OBTOTV24` primary; `ERTOT24`: `1862.206 ms`, median of 4 balanced Latin-square reps) |
| **`fair_c_ms`** | **`2045.076 ms`** (`OBTOTV24` primary; `ERTOT24`: `1833.311 ms`, matched NEON-C `-O3 -mcpu=native` + `restrict`) |
| **`live_ratio`** | **`0.9896×`** (`OBTOTV24`: `0.99×`; `ERTOT24`: `0.9845×` / `0.98×`) |
| **`prior_ratio`** | `0.9868×` (`OBTOTV24`: `2,055.4 / 2,082.9 ms` = `0.99×`; `ERTOT24`: `1,844.8 / 1,872.1 ms` = `0.99×`) |
| **`handicap_fixed`** | **Symmetric fixes on both engines:** ARM64 replaced 60 `eor.16b` clears with `movi.2d #0`, converted 13 hot 2-branch loops to 1-branch bottom-tested loops, upgraded off-diagonal `gram_4x4_neon` to 9 `ldp_q_post` (0 spills), made `heapsort_f64` child selection branchless (`csel`/`fcsel`), paired `ldp_q` constant loads in `exp_4d`/`log1p_4d`, and hoisted workspace array pointers in `eval_nb2`/`eval_ztnb2`/`eval_logit`/`eval_hurdle_*`; NEON-C added `restrict` qualifiers to all 12 hot kernels and cached `Workspace` pointers |
| **`c_ffast_math_check`** | **PASS** — zero `-ffast-math` / `-Ofast`; strict IEEE-754 FP64 (`clang -O3 -mcpu=native -Wall -Wextra -lm`), max diff vs matched NEON-C `9.77e-15` (`OBTOTV24`) / `9.46e-10` (`ERTOT24`) |
| **`verdict`** | **TIE (`0.99×` office / `0.98×` ER vs matched strict-IEEE-754 NEON-C; `3.42×` / `3.22×` vs Auto-Vec C; `4.75×` / `4.49×` vs Scalar-C; `7.0×` / `5.9×` vs Python/SciPy)** |

---

## License & Data Terms

- **Software:** MIT License — see [`LICENSE`](LICENSE).
- **Survey Microdata (`data/raw/h256dta.zip`, `data/processed/*`):** Public-use AHRQ MEPS 2024 Full-Year Consolidated File (`HC-256`), governed by the [AHRQ MEPS Data Use Agreement (HC-256 Documentation, Section A)](https://meps.ahrq.gov/data_stats/download_data/pufs/h256/h256doc.shtml), which restricts use to statistical reporting and analysis and prohibits any attempt to identify individuals or link with external identifying records.
