from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
per_path = ROOT / "data" / "raw" / "stata" / "Data_in_STATA" / "cperv12025.dta"

cols = ["sec", "st", "sex", "age", "pas", "sas", "mult"]
per = pd.read_stata(per_path, columns=cols, convert_categoricals=False)

# Convert coded columns to numbers (blank subsidiary status becomes NaN)
for c in ["sec", "st", "sex", "pas", "sas"]:
    per[c] = pd.to_numeric(per[c].astype(str).str.strip(), errors="coerce")

print("age range:", per["age"].min(), per["age"].max(), "| missing age:", per["age"].isna().sum())
print("unexpected pas codes:", sorted(set(per["pas"].dropna().astype(int)) - {11,12,21,31,41,51,81,91,92,93,94,95,97,99}))

# ---- Outcome: usual status (principal + subsidiary) ----
WORK = [11, 12, 21, 31, 41, 51]
per["employed"] = per["pas"].isin(WORK) | per["sas"].isin(WORK)
per["unemployed"] = per["pas"].eq(81) & ~per["employed"]
per["in_lf"] = per["employed"] | per["unemployed"]

pop = per[per["age"] >= 15].copy()

def rate(df, flag="in_lf"):
    return 100 * (df["mult"] * df[flag]).sum() / df["mult"].sum()

def table(df, flag="in_lf"):
    return {
        "Overall": rate(df, flag),
        "Rural": rate(df[df.sec == 1], flag),
        "Urban": rate(df[df.sec == 2], flag),
    }

for name, sx in [("Female", 2), ("Male", 1)]:
    d = pop[pop.sex == sx]
    print(f"\n{name}, age 15+, usual status (ps+ss), weighted LFPR (%):")
    for k, v in table(d).items():
        print(f"  {k:8s} {v:6.1f}")
    print(f"  Unweighted overall: {100 * d['in_lf'].mean():.1f}   (n = {len(d):,})")

# ---- State-level female LFPR (saved for later) ----
f = pop[pop.sex == 2].copy()
f["w_lf"] = f["mult"] * f["in_lf"]
state = (f.groupby("st")
           .agg(w_lf=("w_lf", "sum"), w=("mult", "sum"), n=("mult", "size"))
           .reset_index())
state["female_lfpr"] = 100 * state["w_lf"] / state["w"]
state = state[["st", "female_lfpr", "n"]]