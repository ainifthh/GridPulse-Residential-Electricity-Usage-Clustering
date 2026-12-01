"""
05b_ses_validation.py
---------------------------------------------------------------
Addresses supervisor feedback Question 2: validating the SES (Acorn)
association with clusters using a formal statistical test rather than
just the descriptive % breakdown table.

Runs a Chi-square test of independence between cluster membership and
Acorn SES group — tests whether the association you're seeing in the
breakdown table is statistically significant, or could plausibly be
due to chance given your sample size.

Usage:
    python 05b_ses_validation.py
"""

import pandas as pd
import numpy as np
from pathlib import Path
from scipy.stats import chi2_contingency

OUT_DIR = Path(__file__).resolve().parent.parent / "outputs"

CLUSTER_COL = "cluster_KMeans"   # change if your chosen column is named differently
SES_COL = "Acorn_grouped"        # change to match your actual column name if different


def run_chi_square(df, cluster_col=CLUSTER_COL, ses_col=SES_COL):
    table = pd.crosstab(df[cluster_col], df[ses_col])
    print("Contingency table (observed counts):")
    print(table)

    chi2, p, dof, expected = chi2_contingency(table)

    print(f"\nChi-square statistic: {chi2:.4f}")
    print(f"Degrees of freedom:   {dof}")
    print(f"p-value:              {p:.6f}")

    print("\nExpected counts (if cluster and SES were independent):")
    print(pd.DataFrame(expected, index=table.index, columns=table.columns).round(1))

    alpha = 0.05
    if p < alpha:
        verdict = f"SIGNIFICANT at alpha={alpha}: reject the null hypothesis of independence."
        interpretation = ("There IS a statistically significant association between cluster "
                           "membership and Acorn SES group — the SES differences you observed "
                           "in the descriptive breakdown are unlikely to be due to chance alone.")
    else:
        verdict = f"NOT significant at alpha={alpha}: cannot reject the null hypothesis of independence."
        interpretation = ("The observed SES differences between clusters could plausibly be due "
                           "to chance given this sample size — treat the descriptive breakdown as "
                           "suggestive rather than statistically confirmed.")

    print(f"\n{verdict}")
    print(interpretation)

    # Cramer's V: effect size for the association (0 = no association, 1 = perfect association)
    # more informative than p-value alone, especially with large n where even tiny
    # associations become "significant"
    n = table.values.sum()
    min_dim = min(table.shape) - 1
    cramers_v = np.sqrt(chi2 / (n * min_dim)) if min_dim > 0 else float("nan")
    print(f"\nCramer's V (effect size): {cramers_v:.4f}")
    if cramers_v < 0.1:
        strength = "negligible"
    elif cramers_v < 0.3:
        strength = "small/weak"
    elif cramers_v < 0.5:
        strength = "moderate"
    else:
        strength = "strong"
    print(f"  -> interpreted as a {strength} association")

    return chi2, p, dof, cramers_v


if __name__ == "__main__":
    path = OUT_DIR / "final_household_profiles.csv"
    if not path.exists():
        path = OUT_DIR / "household_features_clustered.csv"
    df = pd.read_csv(path)

    print(f"Loaded {len(df)} households from {path.name}")
    print(f"Available columns: {list(df.columns)}\n")

    chi2, p, dof, cramers_v = run_chi_square(df)

    print("\n" + "=" * 70)
    print("REMINDER — the ecological fallacy caveat (still applies regardless")
    print("of the test result above):")
    print("=" * 70)
    print("""
Acorn classifies at the AREA (postcode) level, not per household. A
significant chi-square result tells you cluster membership and AREA-
LEVEL SES are statistically associated — it does NOT prove that the
actual household's income drives their usage pattern, since two
households in the same Acorn area can have very different individual
incomes. State this limitation explicitly in your report regardless
of whether the test comes back significant.
""")
