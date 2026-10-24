from pathlib import Path
import warnings
import numpy as np
import pandas as pd
import statsmodels.api as sm
import statsmodels.formula.api as smf

# statsmodels warns that robust covariance is 'not fully supported' with freq_weights.
# Point estimates are the weighted-logit estimates; SEs are cluster-robust (strata ignored).
warnings.filterwarnings("ignore", message="cov_type not fully supported")

# Technical education overlaps almost completely with the diploma/certificate category,
# so including both makes each coefficient hard to read on its own. Default: leave it out.
INCLUDE_TECH_EDU = False

ROOT = Path(__file__).resolve().parents[1]
df = pd.read_csv(ROOT / "data" / "processed" / "women_15plus_analysis.csv")

# ---- Prepare ----
df["w"] = df["mult"] / df["mult"].mean()            # weights rescaled to mean 1
df["cluster_id"] = df["st"].astype(str) + "_" + df["sector"] + "_" + df["mfsu"].astype(str)
df["in_lf"] = df["in_lf"].astype(int)

EDU6 = {"Not literate": "Not literate",
        "Below primary": "Below secondary", "Primary": "Below secondary",
        "Upper primary": "Below secondary",
        "Secondary": "Secondary", "Higher secondary": "Higher secondary",
        "Diploma/certificate": "Diploma/certificate",
        "Graduate": "Graduate", "Postgraduate+": "Postgraduate+"}
df["edu6"] = df["edu"].map(EDU6)

NEEDED = ["in_lf", "age", "age_grp", "edu6", "marital", "sector", "social_grp",
          "religion", "mpce_q", "hh_size_c", "tech_edu", "state", "w", "cluster_id"]
df = df.dropna(subset=NEEDED).reset_index(drop=True)

CAT = {
    "edu6":       ("Not literate",
                   ["Not literate", "Below secondary", "Secondary", "Higher secondary",
                    "Diploma/certificate", "Graduate", "Postgraduate+"]),
    "marital":    ("Married", ["Married", "Never married", "Widowed", "Divorced/separated"]),
    "sector":     ("Rural", ["Rural", "Urban"]),
    "social_grp": ("General/Other", ["General/Other", "OBC", "SC", "ST"]),
    "religion":   ("Hindu", ["Hindu", "Muslim", "Christian", "Sikh", "Other"]),
    "mpce_q":     (1, [1, 2, 3, 4, 5]),
}

def term(col, ref):
    r = f"'{ref}'" if isinstance(ref, str) else ref
    return f"C({col}, Treatment({r}))"

def build_formula(age_part):
    parts = ([age_part] + [term(c, CAT[c][0]) for c in CAT] + ["hh_size_c"]
             + (["tech_edu"] if INCLUDE_TECH_EDU else []) + ["C(state)"])
    return "in_lf ~ " + " + ".join(parts)

def ame_cat(res, d, col, ref, levels):
    base = d.copy(); base[col] = ref
    p0 = np.average(res.predict(base), weights=d["w"])
    out = {}
    for lv in levels:
        if lv == ref:
            continue
        tmp = d.copy(); tmp[col] = lv
        out[lv] = 100 * (np.average(res.predict(tmp), weights=d["w"]) - p0)
    return out

def run(d, formula, label, tag):
    print("\n" + "=" * 70)
    print(label, "| n =", f"{len(d):,}", "| clusters =", d["cluster_id"].nunique())
    model = smf.glm(formula, data=d, family=sm.families.Binomial(), freq_weights=d["w"])
    res = model.fit(cov_type="cluster", cov_kwds={"groups": pd.factorize(d["cluster_id"])[0]})

    ci = res.conf_int()
    tab = pd.DataFrame({"odds_ratio": np.exp(res.params),
                        "ci_low": np.exp(ci[0]), "ci_high": np.exp(ci[1]),
                        "p_value": res.pvalues})
    tab = tab[~tab.index.str.contains("state") & (tab.index != "Intercept")].round(3)
    print("\nOdds ratios (state fixed effects not shown; cluster-robust CIs):")
    print(tab.to_string())

    rows = []
    for col, (ref, levels) in CAT.items():
        for lv, v in ame_cat(res, d, col, ref, levels).items():
            rows.append({"variable": col, "level": lv, "vs_reference": ref, "AME_pct_points": round(v, 2)})
    d1 = d.copy(); d1["hh_size_c"] = d1["hh_size_c"] + 1
    rows.append({"variable": "hh_size_c", "level": "+1 person", "vs_reference": "",
                 "AME_pct_points": round(100 * (np.average(res.predict(d1), weights=d["w"])
                                                - np.average(res.predict(d), weights=d["w"])), 2)})
    if INCLUDE_TECH_EDU:
        d2 = d.copy(); d2["tech_edu"] = 1
        d3 = d.copy(); d3["tech_edu"] = 0
        rows.append({"variable": "tech_edu", "level": "yes vs no", "vs_reference": "",
                     "AME_pct_points": round(100 * (np.average(res.predict(d2), weights=d["w"])
                                                    - np.average(res.predict(d3), weights=d["w"])), 2)})
    ame = pd.DataFrame(rows)
    print("\nAverage marginal effects (percentage points of participation probability):")
    print(ame.to_string(index=False))

    out = ROOT / "reports"; out.mkdir(exist_ok=True)
    suffix = "_with_tech" if INCLUDE_TECH_EDU else "_no_tech"
    tab.to_csv(out / f"odds_ratios_{tag}{suffix}.csv")
    ame.to_csv(out / f"marginal_effects_{tag}{suffix}.csv", index=False)
    return res

# ---- Model A (primary): prime-age women 25-59 ----
A = df[(df["age"] >= 25) & (df["age"] <= 59)].copy()
run(A, build_formula("age + I(age**2)"), "MODEL A: women aged 25-59", "prime_age")

# ---- Model B (robustness): all women 15+, age groups instead of a polynomial ----
B = df.copy()
run(B, build_formula(term("age_grp", "25-34")), "MODEL B: women aged 15+", "all_15plus")