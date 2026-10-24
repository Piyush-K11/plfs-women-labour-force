from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
S = ROOT / "data" / "raw" / "stata" / "Data_in_STATA"

per = pd.read_stata(
    S / "cperv12025.dta",
    columns=["sex", "age", "marst", "rel", "gedu_lvl", "tedu_lvl",
             "curr_att", "voc", "mfsu", "sss", "ssu", "sec", "st", "mult"],
    convert_categoricals=False,
)
hh = pd.read_stata(
    S / "chhv12025.dta",
    columns=["mfsu", "sss", "ssu", "hh_size", "hhtype", "relg", "sg",
             "hce_tot", "inc_tot"],
    convert_categoricals=False,
)

# Person-level predictors
for c in ["marst", "rel", "gedu_lvl", "tedu_lvl", "curr_att", "voc"]:
    print(f"\n--- {c} ---")
    print(per[c].value_counts(dropna=False).sort_index().head(30))

# Household-level predictors
for c in ["hhtype", "relg", "sg", "hh_size"]:
    print(f"\n--- {c} (household file) ---")
    print(hh[c].value_counts(dropna=False).sort_index().head(30))

# Consumption and income
for c in ["hce_tot", "inc_tot"]:
    x = pd.to_numeric(hh[c], errors="coerce")
    print(f"\n--- {c} ---")
    print(x.describe())
    print("missing/blank:", x.isna().sum())

# Can every person be linked to a household?
key = ["mfsu", "sss", "ssu"]
m = per.merge(hh[key].drop_duplicates(), on=key, how="left", indicator=True)
print("\nShare of persons matched to a household:", (m["_merge"] == "both").mean())

# Women 15+ with missing attendance info
women = per[(per["age"] >= 15) & (per["sex"].astype(str).str.strip() == "2")]
print("Women 15+:", len(women))
print("curr_att missing or blank among them:",
      (women["curr_att"].isna() | (women["curr_att"].astype(str).str.strip() == "")).sum())