from pathlib import Path
import pandas as pd
from pandas.io.stata import StataReader

ROOT = Path(__file__).resolve().parents[1]
STATA = ROOT / "data" / "raw" / "stata" / "Data_in_STATA"
hh_path = STATA / "chhv12025.dta"
per_path = STATA / "cperv12025.dta"

# ---- 1. Household file (small enough to load fully) ----
hh = pd.read_stata(hh_path, convert_categoricals=False)
print("Household file:", hh.shape)            # expect (270472, 48)

# ---- 2. Person file: only the columns we need now ----
per_cols = ["sch", "qtr", "month", "visit", "panel", "sec", "st", "mfsu", "sss",
            "ssu", "srl", "sex", "age", "marst", "pas", "sas", "acws", "mult"]
per = pd.read_stata(per_path, columns=per_cols, convert_categoricals=False)
print("Person file (selected columns):", per.shape)   # expect 1148634 rows
print(per.dtypes)

# ---- 3. Which value-label sets exist in the Stata file? ----
with StataReader(per_path) as r:
    labels = r.value_labels()
print("\nNumber of label sets:", len(labels))
print(list(labels.keys())[:40])

# ---- 4. Labelled view of the key variables ----
try:
    lab = pd.read_stata(per_path, columns=["sex", "sec", "pas", "sas", "marst"],
                        convert_categoricals=True)
    for c in lab.columns:
        print(f"\n--- {c} (labelled) ---")
        print(lab[c].value_counts(dropna=False).head(25))
except Exception as e:
    print("\nLabelled read failed:", e)

# ---- 5. Do households repeat across months/visits? ----
for c in ["sch", "visit", "panel", "qtr", "month", "sec"]:
    print(f"\n{c}")
    print(per[c].value_counts(dropna=False).sort_index().head(15))

# ---- 6. Key uniqueness ----
hh_key = ["mfsu", "sss", "ssu"]
print("\nHousehold-file duplicate keys:", hh.duplicated(hh_key).sum())
print("Person-file duplicate person keys:", per.duplicated(hh_key + ["srl"]).sum())

# ---- 7. Weight sanity check ----
print("\nmult summary:")
print(per["mult"].describe())