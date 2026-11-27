"""
California House Prices: OLS diagnostics, multicollinearity and robust SEs.

Install:
    pip install pandas numpy scikit-learn statsmodels matplotlib scipy

Run:
    python house_price_analysis.py

The script downloads the California Housing dataset on first run, saves plots,
prints model diagnostics, and appends measured results/answers to README.md.
"""
from pathlib import Path
import warnings

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import statsmodels.api as sm
from scipy import stats
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.metrics import mean_squared_error
from statsmodels.stats.diagnostic import het_breuschpagan
from statsmodels.stats.outliers_influence import variance_inflation_factor

OUT = Path(__file__).resolve().parent
README = OUT / "README.md"
FEATURES = [
    "MedInc", "HouseAge", "AveRooms", "AveBedrms",
    "Population", "AveOccup", "Latitude", "Longitude"
]
TARGET = "MedHouseVal"


def rmse(y_true, y_pred):
    return float(np.sqrt(mean_squared_error(y_true, y_pred)))


def main():
    print("Loading California Housing dataset...")
    housing = fetch_california_housing(as_frame=True)
    df = housing.frame.copy()

    X = df[FEATURES].astype(float)
    y = df[TARGET].astype(float)

    # 1. OLS model using all eight predictors
    X_const = sm.add_constant(X, has_constant="add")
    ols = sm.OLS(y, X_const).fit()
    print("\n========== OLS SUMMARY ==========")
    print(ols.summary())
    print(f"\nR-squared:         {ols.rsquared:.6f}")
    print(f"Adjusted R-squared:{ols.rsquared_adj:.6f}")

    significant = [
        (name, float(ols.params[name]), float(ols.pvalues[name]))
        for name in FEATURES if ols.pvalues[name] < 0.05
    ]
    print("\nSignificant predictors at alpha=0.05:")
    for name, coef, pval in significant:
        print(f"  {name}: coefficient={coef:.6f}, p-value={pval:.6g}")

    # 2. Residual diagnostics
    fitted = ols.fittedvalues
    residuals = ols.resid

    fig, ax = plt.subplots(figsize=(9, 5.5))
    ax.scatter(fitted, residuals, alpha=0.22, s=10)
    ax.axhline(0, color="red", linestyle="--", linewidth=1)
    ax.set(title="Residuals vs Fitted Values", xlabel="Fitted MedHouseVal",
           ylabel="OLS residuals")
    fig.tight_layout()
    fig.savefig(OUT / "residuals_vs_fitted.png", dpi=160)
    plt.close(fig)

    fig = sm.qqplot(residuals, line="45", fit=True)
    fig.set_size_inches(7, 6)
    fig.tight_layout()
    fig.savefig(OUT / "residuals_qq.png", dpi=160)
    plt.close(fig)

    bp_lm, bp_lm_p, bp_f, bp_f_p = het_breuschpagan(residuals, X_const)
    print("\nBreusch-Pagan test:")
    print(f"  LM statistic={bp_lm:.6f}, LM p-value={bp_lm_p:.6g}")
    print(f"  F statistic ={bp_f:.6f}, F p-value ={bp_f_p:.6g}")

    # 3. VIF for each predictor (constant excluded)
    vif_table = pd.DataFrame({
        "Predictor": FEATURES,
        "VIF": [variance_inflation_factor(X_const.values, i + 1)
                for i in range(len(FEATURES))]
    }).sort_values("VIF", ascending=False)
    print("\nVIF:")
    print(vif_table.to_string(index=False))
    high_vif = vif_table.loc[vif_table["VIF"] > 5, "Predictor"].tolist()

    # 4. HC3 heteroscedasticity-robust covariance estimator
    hc3 = ols.get_robustcov_results(cov_type="HC3")
    hc3_se = pd.Series(hc3.bse, index=X_const.columns)
    se_comparison = pd.DataFrame({
        "Conventional OLS SE": ols.bse[["MedInc", "AveRooms"]],
        "HC3 robust SE": hc3_se[["MedInc", "AveRooms"]],
    })
    print("\nStandard-error comparison:")
    print(se_comparison.to_string())

    # Out-of-sample comparison: full model vs model excluding the two
    # room-composition variables most directly implicated in the question.
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.20, random_state=42
    )
    full_train = sm.OLS(
        y_train, sm.add_constant(X_train, has_constant="add")
    ).fit()
    reduced_features = [c for c in FEATURES if c not in ["AveRooms", "AveBedrms"]]
    reduced_train = sm.OLS(
        y_train,
        sm.add_constant(X_train[reduced_features], has_constant="add")
    ).fit()

    full_rmse = rmse(
        y_test,
        full_train.predict(sm.add_constant(X_test, has_constant="add"))
    )
    reduced_rmse = rmse(
        y_test,
        reduced_train.predict(
            sm.add_constant(X_test[reduced_features], has_constant="add")
        )
    )
    print("\nTest-set RMSE (80/20 split, random_state=42):")
    print(f"  Full eight-feature model: {full_rmse:.6f}")
    print(f"  Without AveRooms/AveBedrms: {reduced_rmse:.6f}")

    medinc = float(ols.params["MedInc"])
    medinc_dollars = medinc * 100_000
    capped_count = int((y >= 5.0).sum())
    capped_pct = capped_count / len(y) * 100

    # Build a results section that puts the dataset-specific answers in README.
    sig_text = ", ".join(
        f"{n} (coef={c:.4f}, p={p:.3g})" for n, c, p in significant
    ) or "None"
    vif_text = ", ".join(
        f"{r.Predictor} ({r.VIF:.2f})"
        for r in vif_table.itertuples() if r.VIF > 5
    ) or "None"
    if full_rmse < reduced_rmse:
        rmse_interpretation = (
            "The full model has the lower test RMSE. Keeping the correlated "
            "room variables helps predictive performance on this split, even "
            "though their individual coefficients may be unstable."
        )
    elif full_rmse > reduced_rmse:
        rmse_interpretation = (
            "The reduced model has the lower test RMSE on this split. Removing "
            "the two room variables slightly improves generalization here; "
            "this does not prove multicollinearity always harms prediction."
        )
    else:
        rmse_interpretation = (
            "Both models have effectively equal test RMSE on this split, "
            "suggesting the room variables add little predictive value here."
        )

    results = f"""
## Results generated by `house_price_analysis.py`

* **R-squared:** {ols.rsquared:.4f}
* **Adjusted R-squared:** {ols.rsquared_adj:.4f}
* **Significant predictors (p < 0.05):** {sig_text}
* **Breusch–Pagan:** LM={bp_lm:.3f}, p-value={bp_lm_p:.4g}. {"Evidence of heteroscedasticity (reject constant variance at 5%)." if bp_lm_p < 0.05 else "No statistically significant evidence of heteroscedasticity at 5%."}
* **Predictors with VIF > 5:** {vif_text}

### HC3 standard errors

| Predictor | Conventional OLS SE | HC3 robust SE |
|---|---:|---:|
| MedInc | {ols.bse["MedInc"]:.6f} | {hc3_se["MedInc"]:.6f} |
| AveRooms | {ols.bse["AveRooms"]:.6f} | {hc3_se["AveRooms"]:.6f} |

### Answers to the follow-up questions

**1. MedInc, residuals and the capped target**

Holding the other seven features constant, a one-unit increase in `MedInc`
(the dataset measures median income in tens of thousands of US dollars)
is associated with an estimated change of **{medinc:.4f}** in `MedHouseVal`.
Because `MedHouseVal` is measured in units of $100,000, this corresponds to
approximately **${medinc_dollars:,.0f}** in median house value per one-unit
increase in the income feature. This is an association, not a causal effect.

Inspect `residuals_vs_fitted.png`: a random cloud around zero is desirable.
Look for changing vertical spread, curvature, and especially a band or
systematic pattern at the upper fitted values. The dataset target is capped
at 5.0 (i.e. $500,000 in the target's units). There are {capped_count:,}
observations at that cap ({capped_pct:.2f}% of rows). For those districts, the
recorded target does not reveal how far the true value exceeds $500,000.
OLS treats the capped values as if they were exact, uncensored values. This
compresses the upper tail, tends to understate high-end values, and can pull
the fitted relationship downward near the top; residuals there may show a
systematic pattern. The Q-Q plot helps assess departures from normally
distributed residuals, particularly in the tails.

**2. VIF, coefficient interpretation and prediction**

VIF values above 5 in this run: **{vif_text}**. Multicollinearity means
predictors contain overlapping information. `AveRooms` and `AveBedrms` are
related measures of dwelling composition, so their coefficients describe
the effect of changing one while holding the other fixed—a comparison that
may be unusual or weakly represented in the data. Correlation among
predictors can make coefficient estimates sensitive to the sample, inflate
standard errors, widen confidence intervals, and produce counterintuitive
signs (including a sign reversal due to suppression/conditioning). It does
not necessarily mean either variable has no useful relationship with price.

Test-set RMSE using the same 80/20 split (random_state=42):
- Full eight-feature OLS: **{full_rmse:.4f}** (in $100,000 units).
- Model excluding `AveRooms` and `AveBedrms`: **{reduced_rmse:.4f}** (in $100,000 units).

{rmse_interpretation} Multicollinearity usually damages the stability and
interpretability of individual coefficients more directly than it damages
the model's overall predictions: correlated variables can still collectively
carry useful predictive information. RMSE is an out-of-sample measure, while
VIF is a diagnostic of predictor redundancy; neither should be interpreted
as a causal test.
"""

    old = README.read_text(encoding="utf-8") if README.exists() else ""
    marker = "## Results generated by `house_price_analysis.py`"
    if marker in old:
        old = old.split(marker)[0].rstrip()
    README.write_text(old.rstrip() + "\n\n" + results.strip() + "\n", encoding="utf-8")

    print(f"\nPlots saved in: {OUT}")
    print(f"README updated with measured results: {README}")


if __name__ == "__main__":
    main()
