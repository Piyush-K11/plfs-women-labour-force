from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "raw" / "stata" / "Data_in_STATA"
OUT = ROOT / "data" / "processed"
OUT.mkdir(parents=True, exist_ok=True)

num = lambda s: pd.to_numeric(s.astype(str).str.strip(), errors="coerce")
KEY = ["mfsu", "sss", "ssu"]

per = pd.read_stata(
    S / "cperv12025.dta",
    columns=KEY + ["sec", "st", "sex", "age", "marst", "rel", "gedu_lvl",
                   "tedu_lvl", "curr_att", "pas", "sas", "mult"],
    convert_categoricals=False,
)
hh = pd.read_stata(
    S / "chhv12025.dta",
    columns=KEY + ["hh_size", "relg", "sg", "hce_tot", "inc_tot"],
    convert_categoricals=False,
)

for c in ["sec", "st", "sex", "marst", "rel", "gedu_lvl", "tedu_lvl", "curr_att", "pas", "sas"]:
    per[c] = num(per[c])
for c in ["hh_size", "relg", "sg", "hce_tot", "inc_tot"]:
    hh[c] = num(hh[c])

df = per.merge(hh, on=KEY, how="left", validate="m:1")

# ---- Outcome: usual status (ps+ss), same rule validated earlier ----
WORK = [11, 12, 21, 31, 41, 51]
df["employed"] = df["pas"].isin(WORK) | df["sas"].isin(WORK)
df["in_lf"] = df["employed"] | (df["pas"].eq(81) & ~df["employed"])

# ---- Household economic status: per-capita expenditure quintiles (all persons, weighted) ----
df["mpce"] = df["hce_tot"] / df["hh_size"]

def weighted_cuts(x, w, probs):
    order = np.argsort(x.values)
    xs, ws = x.values[order], w.values[order]
    cw = np.cumsum(ws) / ws.sum()
    return [xs[min(np.searchsorted(cw, p), len(xs) - 1)] for p in probs]

cuts = weighted_cuts(df["mpce"], df["mult"], [0.2, 0.4, 0.6, 0.8])
df["mpce_q"] = np.digitize(df["mpce"], cuts, right=True) + 1     # 1 = poorest, 5 = richest
print("MPCE quintile cut-points (Rs):", [round(c) for c in cuts])

# ---- Sample: women aged 15+ ----
w = df[(df["sex"] == 2) & (df["age"] >= 15)].copy()
print("Women 15+:", len(w))

# ---- Grouped predictors ----
w["age_grp"] = pd.cut(w["age"], [14, 24, 34, 44, 59, 200],
                      labels=["15-24", "25-34", "35-44", "45-59", "60+"])
w["marital"] = w["marst"].map({1: "Never married", 2: "Married", 3: "Widowed", 4: "Divorced/separated"})
w["edu"] = w["gedu_lvl"].map({1: "Not literate", 2: "Below primary", 3: "Below primary",
                              4: "Below primary", 5: "Below primary", 6: "Primary",
                              7: "Upper primary", 8: "Secondary", 10: "Higher secondary",
                              11: "Diploma/certificate", 12: "Graduate", 13: "Postgraduate+"})
w["relation"] = w["rel"].map({1: "Head", 2: "Spouse of head", 3: "Married child", 4: "Child's spouse",
                              5: "Unmarried child", 6: "Grandchild", 7: "Parent/in-law",
                              8: "Other relative", 9: "Non-relative"})
w["religion"] = w["relg"].map({1: "Hindu", 2: "Muslim", 3: "Christian", 4: "Sikh"}).fillna("Other")
w["social_grp"] = w["sg"].map({1: "ST", 2: "SC", 3: "OBC", 9: "General/Other"})
w["sector"] = w["sec"].map({1: "Rural", 2: "Urban"})
w["tech_edu"] = (w["tedu_lvl"] > 1).astype(int)
w["hh_size_c"] = w["hh_size"].clip(upper=10)
w["any_nonlabour_inc"] = (w["inc_tot"] > 0).astype(int)

STATES = {1: "Jammu & Kashmir", 2: "Himachal Pradesh", 3: "Punjab", 4: "Chandigarh", 5: "Uttarakhand",
          6: "Haryana", 7: "Delhi", 8: "Rajasthan", 9: "Uttar Pradesh", 10: "Bihar", 11: "Sikkim",
          12: "Arunachal Pradesh", 13: "Nagaland", 14: "Manipur", 15: "Mizoram", 16: "Tripura",
          17: "Meghalaya", 18: "Assam", 19: "West Bengal", 20: "Jharkhand", 21: "Odisha",
          22: "Chhattisgarh", 23: "Madhya Pradesh", 24: "Gujarat", 27: "Maharashtra",
          28: "Andhra Pradesh", 29: "Karnataka", 30: "Goa", 31: "Lakshadweep", 32: "Kerala",
          33: "Tamil Nadu", 34: "Puducherry", 35: "Andaman & Nicobar", 36: "Telangana", 37: "Ladakh"}
w["state"] = w["st"].map(STATES).fillna("State code " + w["st"].astype(int).astype(str))

# ---- Weighted LFPR by group ----
w["w_lf"] = w["mult"] * w["in_lf"]

def show(col):
    t = w.groupby(col, observed=True).agg(w_lf=("w_lf", "sum"), wt=("mult", "sum"), n=("mult", "size"))
    t["LFPR_%"] = (100 * t["w_lf"] / t["wt"]).round(1)
    print(f"\n--- {col} ---")
    print(t[["LFPR_%", "n"]])

for c in ["age_grp", "edu", "marital", "relation", "religion", "social_grp",
          "sector", "mpce_q", "tech_edu", "any_nonlabour_inc"]:
    show(c)

# ---- Checks on curr_att and students ----
w["att_blank"] = w["curr_att"].isna()
print("\nShare of curr_att blank, by age group:")
print(w.groupby("age_grp", observed=True)["att_blank"].mean().round(3))
print("\nShare with principal status 'student' (91), by age group:")
print(w.assign(student=w["pas"].eq(91)).groupby("age_grp", observed=True)["student"].mean().round(3))

# ---- Save (data/processed is git-ignored) ----
keep = ["state", "st", "sector", "age", "age_grp", "marital", "edu", "relation", "religion",
        "social_grp", "tech_edu", "hh_size_c", "mpce", "mpce_q", "any_nonlabour_inc",
        "in_lf", "mult", "mfsu"]
w[keep].to_csv(OUT / "women_15plus_analysis.csv", index=False)
print("\nSaved", OUT / "women_15plus_analysis.csv")