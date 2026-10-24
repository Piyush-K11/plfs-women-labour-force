from pathlib import Path
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
per_path = ROOT / "data" / "raw" / "stata" / "Data_in_STATA" / "cperv12025.dta"
num = lambda s: pd.to_numeric(s.astype(str).str.strip(), errors="coerce")

per = pd.read_stata(per_path, columns=["sec", "sex", "age", "gedu_lvl", "pas", "mult"],
                    convert_categoricals=False)
for c in ["sec", "sex", "gedu_lvl", "pas"]:
    per[c] = num(per[c])

w = per[(per["sex"] == 2) & (per["age"] >= 25) & (per["age"] <= 59)].copy()

EDU6 = {1: "Not literate", 2: "Below secondary", 3: "Below secondary", 4: "Below secondary",
        5: "Below secondary", 6: "Below secondary", 7: "Below secondary",
        8: "Secondary", 10: "Higher secondary", 11: "Diploma/certificate",
        12: "Graduate", 13: "Postgraduate+"}
EDU_ORDER = ["Not literate", "Below secondary", "Secondary", "Higher secondary",
             "Diploma/certificate", "Graduate", "Postgraduate+"]
w["edu6"] = w["gedu_lvl"].map(EDU6)

STATUS = {11: "Self-employed", 12: "Self-employed", 21: "Unpaid family worker",
          31: "Regular salaried", 41: "Casual labour", 51: "Casual labour",
          81: "Unemployed", 92: "Domestic duties", 93: "Domestic duties"}
w["status"] = w["pas"].map(STATUS).fillna("Other, not in labour force")
COLS = ["Self-employed", "Unpaid family worker", "Regular salaried", "Casual labour",
        "Unemployed", "Domestic duties", "Other, not in labour force"]

def table(d):
    t = d.groupby(["edu6", "status"])["mult"].sum().unstack(fill_value=0)
    t = t.reindex(columns=COLS, fill_value=0).reindex(EDU_ORDER)
    t = 100 * t.div(t.sum(axis=1), axis=0)
    t["n_women"] = d.groupby("edu6").size().reindex(EDU_ORDER)
    return t.round(1)

out = ROOT / "reports"; out.mkdir(exist_ok=True)
for label, d in [("All sectors", w), ("Rural", w[w.sec == 1]), ("Urban", w[w.sec == 2])]:
    t = table(d)
    print(f"\n=== Women 25-59, principal activity status by education: {label} (weighted row %) ===")
    print(t.to_string())
    t.to_csv(out / f"work_status_by_education_{label.replace(' ', '_').lower()}.csv")