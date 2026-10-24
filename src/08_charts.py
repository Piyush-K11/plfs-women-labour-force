from pathlib import Path
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
REP = ROOT / "reports"
FIG = REP / "figures"
FIG.mkdir(parents=True, exist_ok=True)

NOTE = "Source: PLFS Calendar Year 2025 (MoSPI/NSO), unit-level data; author's calculations, survey-weighted."
BLUE, ORANGE, GREY = "#2B6CB0", "#DD6B20", "#718096"
plt.rcParams.update({"font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.titleweight": "bold", "axes.titlesize": 11})

df = pd.read_csv(ROOT / "data" / "processed" / "women_15plus_analysis.csv")
df["in_lf"] = df["in_lf"].astype(int)
df["w_lf"] = df["mult"] * df["in_lf"]

def lfpr(d, by):
    g = d.groupby(by, observed=True).agg(w_lf=("w_lf", "sum"), w=("mult", "sum"), n=("mult", "size"))
    g["lfpr"] = 100 * g["w_lf"] / g["w"]
    return g

def footer(fig):
    fig.text(0.01, 0.005, NOTE, fontsize=7.5, color=GREY, ha="left", va="bottom")

overall = 100 * df["w_lf"].sum() / df["mult"].sum()
print(f"Check: weighted female LFPR, women 15+ = {overall:.1f}%")

# ---------------- 1. Age profile by sector ----------------
edges = list(range(15, 75, 5)) + [200]
labels = [f"{a}-{a+4}" for a in range(15, 70, 5)] + ["70+"]
df["age_band"] = pd.cut(df["age"], bins=edges, right=False, labels=labels)

fig, ax = plt.subplots(figsize=(8, 4.8))
ax.plot(labels, lfpr(df, "age_band")["lfpr"].reindex(labels), color="black", lw=2.2, marker="o", label="All women")
for sec, col in [("Rural", BLUE), ("Urban", ORANGE)]:
    g = lfpr(df[df["sector"] == sec], "age_band")["lfpr"].reindex(labels)
    ax.plot(labels, g, color=col, lw=1.8, marker="o", ms=4, label=sec)
ax.set_ylabel("Labour force participation rate (%)")
ax.set_xlabel("Age group")
ax.set_ylim(0, None)
ax.set_title("Female labour force participation by age and sector, India 2025")
ax.legend(frameon=False)
fig.tight_layout(rect=(0, 0.04, 1, 1)); footer(fig)
fig.savefig(FIG / "01_age_profile.png", dpi=200); plt.close(fig)

# ---------------- 2. Education: raw rate and adjusted difference (women 25-59) ----------------
EDU6 = {"Not literate": "Not literate", "Below primary": "Below secondary", "Primary": "Below secondary",
        "Upper primary": "Below secondary", "Secondary": "Secondary", "Higher secondary": "Higher secondary",
        "Diploma/certificate": "Diploma/certificate", "Graduate": "Graduate", "Postgraduate+": "Postgraduate+"}
ORDER = ["Not literate", "Below secondary", "Secondary", "Higher secondary",
         "Diploma/certificate", "Graduate", "Postgraduate+"]
df["edu6"] = df["edu"].map(EDU6)
pa = df[(df["age"] >= 25) & (df["age"] <= 59)]
raw = lfpr(pa, "edu6")["lfpr"].reindex(ORDER)

ame_path = REP / "marginal_effects_prime_age_no_tech.csv"
ame = pd.read_csv(ame_path)
ame = ame[ame["variable"] == "edu6"].set_index("level")["AME_pct_points"]
ame = ame.reindex(ORDER)
ame.loc["Not literate"] = 0.0                 # reference group = 0

fig, axes = plt.subplots(1, 2, figsize=(12, 4.8))
axes[0].bar(ORDER, raw.values, color=BLUE)
axes[0].set_title("A. Raw participation rate by education\n(women aged 25-59)")
axes[0].set_ylabel("Labour force participation rate (%)")
for i, v in enumerate(raw.values):
    axes[0].text(i, v + 0.8, f"{v:.0f}", ha="center", fontsize=8)
cols = [GREY if v == 0 else (BLUE if v > 0 else ORANGE) for v in ame.values]
axes[1].bar(ORDER, ame.values, color=cols)
axes[1].axhline(0, color="black", lw=0.8)
axes[1].set_title("B. Adjusted difference vs. non-literate women\n(percentage points; logit marginal effects)")
axes[1].set_ylabel("Percentage points")
span = max(ame.max(), 0) - min(ame.min(), 0)
off = 0.03 * span
for i, v in enumerate(ame.values):
    if np.isnan(v):
        continue
    axes[1].text(i, v + (off if v >= 0 else -off), f"{v:.1f}", ha="center",
                 va="bottom" if v >= 0 else "top", fontsize=8)
axes[1].margins(y=0.18)
for a in axes:
    a.tick_params(axis="x", rotation=35)
    for t in a.get_xticklabels():
        t.set_ha("right")
fig.tight_layout(rect=(0, 0.08, 1, 1)); footer(fig)
fig.text(0.01, 0.04, "Panel B controls for state, sector, age, marital status, social group, religion, household size and expenditure quintile.",
         fontsize=7.5, color=GREY, ha="left", va="bottom")
fig.savefig(FIG / "02_education_raw_vs_adjusted.png", dpi=200); plt.close(fig)

# ---------------- 3. Work-status composition by education ----------------
COLS = ["Self-employed", "Unpaid family worker", "Regular salaried", "Casual labour",
        "Unemployed", "Domestic duties", "Other, not in labour force"]
COLORS = ["#2B6CB0", "#63B3ED", "#2F855A", "#9AE6B4", "#DD6B20", "#A0AEC0", "#E2E8F0"]
fig, axes = plt.subplots(1, 2, figsize=(13, 5), sharey=True)
for ax, name in zip(axes, ["rural", "urban"]):
    t = pd.read_csv(REP / f"work_status_by_education_{name}.csv", index_col=0).reindex(ORDER)[COLS]
    bottom = np.zeros(len(t))
    for c, colr in zip(COLS, COLORS):
        ax.bar(t.index, t[c].values, bottom=bottom, color=colr, label=c, width=0.8)
        bottom += t[c].values
    ax.set_title(f"{name.capitalize()}")
    ax.tick_params(axis="x", rotation=35)
    for tl in ax.get_xticklabels():
        tl.set_ha("right")
axes[0].set_ylabel("Share of women (%)")
axes[1].legend(loc="center left", bbox_to_anchor=(1.01, 0.5), frameon=False)
fig.suptitle("Principal activity status of women aged 25-59, by education", fontweight="bold", fontsize=12)
fig.tight_layout(rect=(0, 0.04, 1, 0.95)); footer(fig)
fig.savefig(FIG / "03_work_status_by_education.png", dpi=200); plt.close(fig)

# ---------------- 4. State ranking (women 15+) ----------------
st = lfpr(df, "state").sort_values("lfpr")
small = st["n"] < 1500
fig, ax = plt.subplots(figsize=(8, 0.27 * len(st) + 1.8))
ax.hlines(st.index, 0, st["lfpr"], color="#CBD5E0", lw=1)
ax.scatter(st["lfpr"][~small], st.index[~small], color=BLUE, s=36, zorder=3, label="Sample of 1,500+ women")
ax.scatter(st["lfpr"][small], st.index[small], facecolors="white", edgecolors=BLUE, s=36, zorder=3,
           label="Small sample (< 1,500 women): treat with caution")
ax.axvline(overall, color=ORANGE, ls="--", lw=1.2, label=f"India overall ({overall:.1f}%)")
ax.set_xlabel("Labour force participation rate, women aged 15+ (%)")
ax.set_title("Female labour force participation by state/UT, 2025")
ax.legend(frameon=False, loc="lower right", fontsize=8)
fig.tight_layout(rect=(0, 0.03, 1, 1)); footer(fig)
fig.savefig(FIG / "04_state_ranking.png", dpi=200); plt.close(fig)

# ---------------- 5. What predicts participation (ML permutation importance) ----------------
imp = pd.read_csv(REP / "ml_permutation_importance.csv")
NAMES = {"sector": "Rural / urban sector", "state": "State", "age": "Age", "marital": "Marital status",
         "edu6": "Education", "social_grp": "Social group", "religion": "Religion",
         "mpce_q": "Expenditure quintile", "tech_edu": "Technical education", "hh_size_c": "Household size"}
imp["label"] = imp["feature"].map(NAMES).fillna(imp["feature"])
imp = imp.sort_values("AUC_drop")
fig, ax = plt.subplots(figsize=(7.5, 4.5))
ax.barh(imp["label"], imp["AUC_drop"], color=BLUE)
ax.set_xlabel("Drop in weighted AUC when the variable is shuffled")
ax.set_title("Which variables matter most for predicting participation?\n(gradient boosting, held-out data)")
fig.tight_layout(rect=(0, 0.04, 1, 1)); footer(fig)
fig.savefig(FIG / "05_predictor_importance.png", dpi=200); plt.close(fig)

print("Saved figures:")
for p in sorted(FIG.glob("*.png")):
    print(" ", p.name)