# Phase 2 Report — Simulated Retention Offer, A/B Test & Uplift

> **Honesty Statement:** **ALL treatment outcomes are SIMULATED** on top of synthetic 
> B2B SaaS accounts. Results validate the experiment & uplift workflow — *not* real 
> customer responsiveness. No tuning was performed to improve Qini.

- **Assignment snapshot date:** `2025-09-30` (features known on or before date)
- **Offer:** `90_day_retention_discount_15pct` *(discount cost is **NOT** modeled)*
- **Eligibility:** `risk_tier = 'High'` (from `serving.v_latest_account_scores`)
- **Dashboard `Save Rate`:** kept at **`25%`** (Phase 1 assumption, **not** overwritten).

## 1. Power Analysis (Actual Eligible 90-Day Churn Rate)

| Metric | Value |
| :--- | ---: |
| Actual baseline 90-day churn rate (`p0`) | `0.1352` |
| Target churn rate (`p1`, -33% rel) | `0.0906` |
| Required sample **per group** (α=0.05, power=0.80) | `783` |
| Total required (both groups) | `1566` |
| Eligible High-risk accounts available | `1050` |
| Enough accounts for both groups? | **NO — UNDERPOWERED** |
| Approx. MDE (absolute churn drop) at available N | `0.0591` |

## 2. Simulation Formula & Bias Check

For treated accounts with `true_cate < 0` and baseline churn `Y(0) = 1`, we flip `1 → 0` with probability:

```text
flip_p = min(1.0, abs(d) / actual_p0)
```

*Bug fix during audit:* An earlier draft hardcoded `/ 0.20` instead of `/ actual_p0`, causing a `+0.03095` bias (`-0.0678` simulated vs `-0.0988` true) over 200 seeds. Switching the denominator to `actual_p0` eliminates the bias without changing `d`.

| Monte Carlo Check (`n_seeds`) | Value |
| :--- | ---: |
| Seeds | `200` |
| Actual `p0` | `0.13524` |
| Mean stored true effect | `-0.09877` |
| Mean simulated diff (`T − C`) | `-0.10021` (std `0.01495`) |
| Bias (`sim − true`) | **`-0.00144`** |
| Max `abs(d) / p0` (<=1.0 means zero clipping) | `0.8504` |

## 3. Simulated A/B Test Result (1:1 Random Assignment)

> **Effect-size warning:** The simulated effect is **`85.9%` relative** (`-0.1162` abs), which is **much larger than the planned `33%` relative drop** (`-0.0446` abs). That is why the A/B test looks significant even though the cohort is **underpowered** for the planned 33% drop.

| Metric | Value |
| :--- | ---: |
| Treatment / Control N | `525` / `525` |
| Treatment churn rate (**simulated**) | `0.0286` |
| Control churn rate (**simulated**) | `0.1448` |
| Diff (Treatment − Control; negative = good) | `-0.1162` |
| 95% CI | `[-0.1495, -0.0829]` |
| z-stat / p-value | `-6.838` / `0.00000` |
| Statistically significant (p < 0.05)? | YES |

## 4. Uplift Model — EconML `TLearner` (Held-Out Evaluation)

- **Sign convention:** `uplift = -effect` (negative churn delta = churn saved).
- **Train / Held-Out Test split:** `630` / `420` accounts
- **Predicted uplift mean ± std:** `+0.1130` ± `0.0549` (range `[-0.0174, +0.2623]`)
- **Held-out Qini coefficient:** **`+1.5001`**
- **Qini 95% bootstrap CI (500 resamples):** **`[-2.1763, +5.2675]`** (`P(Qini > 0) = 77.8%`)
- **Interpretation:** `uncertain_ci_crosses_zero`

### Audit vs. Isolated Synthetic Truth (`sim_hidden.true_treatment_effects`)

> *Note:* The stored per-account true effect matches the simulation **only on average** (since `flip_p` divides by cohort mean `actual_p0`), so per-account RMSE and Pearson correlation are **approximate**.

| Metric | Value |
| :--- | ---: |
| True uplift mean ± std | `+0.0979` ± `0.0254` |
| `TLearner` RMSE (pred vs true uplift) | **`0.06036`** |
| Constant train avg uplift (`+0.1175`) RMSE | **`0.03211`** |
| `TLearner` beats constant average? | **NO (constant is better)** |
| Pearson correlation (pred vs true uplift) | `+0.0890` |

## Limits & Honest Takeaways

- **Discount cost is NOT modeled:** Offering 15% off ARR applies to both saved accounts and accounts that would have renewed anyway — net ROI will be lower.
- **Dashboard `Save Rate` stays at `25%`** (Phase 1 assumption) and is NOT updated with the simulated A/B effect.
- Reliable subgroup uplift requires **far more data** than average-effect A/B tests.
- Outcomes are **simulated**; re-run on real randomized campaign logs before making budget decisions.
