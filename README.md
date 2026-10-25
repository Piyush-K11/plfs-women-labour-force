# Women's Labour Force Participation in India: PLFS 2025

An end-to-end analysis of what is associated with women being in the labour force in India, using unit-level data from the Periodic Labour Force Survey (PLFS), Calendar Year 2025 (about 1.15 million persons).

The project covers validation against published figures, survey-weighted descriptive analysis, a weighted logistic regression with state fixed effects, a machine-learning comparison with cross-validation grouped by sampling unit, and a breakdown of the kinds of work women do at each education level.

## Research question

> Among women aged 25-59 in India, which individual and household characteristics are associated with labour force participation, how do they differ by sector, and how well can participation be predicted?

The primary sample is women aged 25-59. About half of women aged 15-24 report being students (principal status 91), who are outside the labour force by definition, so including them mixes schooling with work decisions. Women aged 15+ are used as a robustness check.

All results are **associations, not causal effects**.

## Key findings

- **Validation:** weighted usual-status (principal + subsidiary) participation for women and men aged 15+ is **40.0% for women and 79.1% for men**, matching the published PLFS 2025 figures. Unweighted, the female rate would be 38.0%, which is why survey weights matter.
- **Rural-urban gap:** women's participation is 45.9% in rural and 27.7% in urban areas (aged 15+).
- **Education has a U-shaped relationship with participation.** Relative to non-literate women, and holding state, sector, age, marital status, social group, religion, household size and expenditure constant, participation is lower at secondary (-14.6 percentage points) and higher secondary (-16.3 pp) levels, and recovers at diploma (-5.1 pp) and postgraduate level (-0.4 pp, not statistically distinguishable from zero).
- **The U-shape reflects a change in the type of work.** Among women aged 25-59, casual labour and unpaid family work (principal status) make up 26.8% of non-literate women but 2.8% of postgraduate women, while regular salaried work rises from 4.1% to 33.8%. Women with secondary and higher-secondary education have mostly left the first group without reaching the second, and 62-64% of them report domestic duties (about 74-75% in urban areas).
- **Other associations (women 25-59, same controls):** urban -23.1 pp vs rural; ST +20.0 pp, SC +7.2 pp, OBC +6.7 pp vs General/Other; never married +20.6 pp, divorced/separated +20.9 pp, widowed +10.6 pp vs married; Muslim -13.9 pp vs Hindu; each extra household member -0.65 pp.
- **States:** among women aged 15+, participation is lowest in Delhi (13.1%), Haryana (23.8%) and Bihar (24.8%) and highest in hill and north-eastern states such as Himachal Pradesh (64.7%), Nagaland (64.5%) and Meghalaya (64.3%). Small states and UTs have thin samples and noisy rates.
- **Prediction:** out-of-fold weighted AUC is 0.737 for logistic regression and 0.763 for gradient boosting (5 folds grouped by sampling unit). Sector and state are the most important predictors, ahead of age, marital status and education. Performance is lower for urban and highly educated women.

## Figures

| | |
|---|---|
| ![Age profile](reports/figures/01_age_profile.png) | ![Education](reports/figures/02_education_raw_vs_adjusted.png) |
| ![Work status](reports/figures/03_work_status_by_education.png) | ![States](reports/figures/04_state_ranking.png) |

![Predictor importance](reports/figures/05_predictor_importance.png)

## Data

- **Source:** Ministry of Statistics and Programme Implementation (MoSPI), National Statistics Office. *Periodic Labour Force Survey, Calendar Year 2025 (Jan-Dec 2025)*, unit-level data, catalogue ID `DDI-IND-NSO-PLFS-Jan2025-Dec2025`, from the MoSPI Microdata Portal (https://microdata.gov.in/nada/index.php/catalog/284). Accessed 23 October 2026.
- **Files used:** `chhv12025` (household, 270,472 records) and `cperv12025` (person, 1,148,634 records).
- **The raw data is not in this repository.** The data access agreement limits use to the registered applicant. To reproduce the analysis, register for a free account on the portal, accept the data access agreement, download the Stata files, and place them in `data/raw/stata/Data_in_STATA/`.
- **Structure:** every record is a first visit (`visit` = V1, `sch` = 104), there are no duplicate household or person keys, and all persons link to a household.
- **Redesign note:** the PLFS sample design was revamped from January 2025, so this project analyses 2025 only and does not compare with earlier years.

## Method

- **Outcome:** in the labour force by usual status (principal + subsidiary). A person is in the labour force if their principal status is employed (codes 11, 12, 21, 31, 41, 51) or unemployed (81), or if their principal status is outside the labour force but their subsidiary status is an employed code.
- **Weights:** the survey multiplier `mult`. Weighted estimates are used throughout.
- **Regression:** weighted logistic regression with state fixed effects, standard errors clustered by sampling unit (state, sector and first-stage unit). Results are reported as odds ratios with 95% confidence intervals and as average marginal effects in percentage points. The primary model leaves out the technical-education flag because it overlaps almost completely with the diploma/certificate category; a with-flag version is kept in `reports/sensitivity/`.
- **Machine learning:** weighted logistic regression and gradient boosting (`HistGradientBoostingClassifier`), evaluated out of fold with 5-fold `GroupKFold` by sampling unit, using weighted AUC, average precision and Brier score. Variable importance is by permutation on held-out data.
- **Household economic status:** the household consumption expenditure variable (`hce_tot`) divided by household size, grouped into weighted quintiles. It is collected in the PLFS household schedule and is not directly comparable with the dedicated Household Consumption Expenditure Survey.

## Limitations

- Associations only. The data are cross-sectional, and local job availability, childcare, household decision-making and social norms are not measured.
- Standard errors are cluster-robust but ignore the survey's stratification, so they are approximate and probably slightly conservative. Weights are applied as frequency weights.
- Religion and social-group differences capture factors the model does not measure and should not be read as explanations.
- The diploma/certificate group is small (2,164 women aged 25-59), so its estimates are imprecise. The postgraduate result depends on the sample: it is about zero for women 25-59 and positive for women 15+, which include students and older women.
- Expenditure may be affected by women's own earnings, so a weak expenditure association does not show that income is unimportant.
- Principal-status tables (work status by education) do not match the usual-status participation rates exactly.
- The Stata files carry no value labels. Code meanings follow standard NSS/PLFS conventions. They are supported by the published participation totals being reproduced exactly and by category sizes matching known national distributions, but were not checked against an official value-label file.
- Small states and UTs have thin samples, and their rates are noisy (hollow markers in the state chart).

## Possible extensions

- Add interaction terms (for example sector by education) to the logistic model, so the comparison with gradient boosting is fairer.
- Add SHAP explanations to the machine-learning section.
- Decompose urban-rural differences in participation.

## Reproducing the analysis

Requires Python 3.10 or newer.

```
python -m venv .venv
.venv\Scripts\activate          # Windows (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
```

Run the scripts in order from the project root:

| Script | What it does |
|---|---|
| `src/01_load_and_check.py` | Loads both files, checks sizes, visit structure and key uniqueness |
| `src/02_female_lfpr_check.py` | Defines the outcome and validates against the published 40.0% / 79.1% |
| `src/03_explore_predictors.py` | Prints value counts for candidate predictors and checks household linkage |
| `src/04_build_analysis_dataset.py` | Builds the women 15+ analysis dataset and weighted descriptive tables |
| `src/05_logit_models.py` | Weighted logistic regressions with marginal effects (set `INCLUDE_TECH_EDU` for the sensitivity run) |
| `src/06_work_status_by_education.py` | Work-status composition by education and sector |
| `src/07_ml_models.py` | Logistic regression vs gradient boosting with grouped cross-validation |
| `src/08_charts.py` | Produces the figures in `reports/figures/` |

## Repository structure

```
data/raw/        raw microdata (not tracked)
data/processed/  analysis dataset (not tracked)
docs/            DDI metadata (XML)
reports/         result tables, figures, sensitivity runs
src/             analysis scripts
```

## Related work

- **Ravi, S. and Kapoor, M. (2024).** *Female Labour Force Participation Rate: An Observational Analysis of the Periodic Labour Force Survey (PLFS) from 2017-18 to 2022-23.* EAC-PM Working Paper EAC-PM/WP/34/2024, December 2024. [PDF](https://eacpm.gov.in/wp-content/uploads/2024/12/EACPM-WP-Female-LFPR-India.pdf). A descriptive analysis using generalised additive models of how participation varies by state, sector, age, marital status and the presence of children. It reports participation peaking at ages 30-40, lower participation among married women (especially in urban areas), and a persistent rural-urban gap, and it names education, social group and economic sector as topics for future research.
- **UNFPA India, Analytical Paper Series #10 (December 2025).** *Gendered Pattern of Labour Force Participation in India: Trends, Socio-economic Differentials, and Determinants Using PLFS 2023-24.* [PDF](https://india.unfpa.org/sites/default/files/pub-pdf/2date26-date3/Analytical%20Paper%20%2310%20-%20Labour%20Force%20Participation%20in%20India%20-%20Final_0.pdf). Descriptive tables, a logistic regression for ages 20-29, a classification tree and a Fairlie decomposition of the gender gap. It reports a U-shaped relationship between education and women's participation, higher participation among rural and Scheduled Tribe women, and an increase in measured participation that is concentrated in informal, self-employed and unpaid family work.

**How this project relates to them**

- *Consistent:* higher participation in rural than urban areas, highest among ST women, lower odds in larger households, and a U-shaped pattern in education (a trough around secondary and higher-secondary levels in both this project and the UNFPA paper). The samples and reference groups differ (UNFPA: ages 20-29, PLFS 2023-24; this project: ages 25-59, PLFS 2025), so compare the shape of the patterns, not the magnitudes.
- *Extends:* it uses the 2025 microdata under the revised sample design, covers education and social group (which the EAC-PM paper leaves for future work), adds state fixed effects, shows the type of work behind the education pattern, and compares a regression with a machine-learning model under cross-validation grouped by sampling unit.
- *Not comparable:* levels and trends against earlier rounds, because the PLFS sample design changed in January 2025.

## Data access agreement and citation

This analysis uses public-use data obtained under the MoSPI Microdata Portal's data access agreement: non-commercial use, no attempt to identify individuals, and citation of the source. MoSPI bears no responsibility for the use of the data or for any interpretation based on it. Any published write-up based on this analysis should be sent to the address given in the agreement.

Cite as: Ministry of Statistics and Programme Implementation, National Statistics Office, *Periodic Labour Force Survey, Calendar Year 2025*, unit-level data, https://microdata.gov.in.

## Author

Piyush Kumar, BCA student, Jagannath International Management School, Delhi. [GitHub](https://github.com/Piyush-K11) | [LinkedIn](https://www.linkedin.com/in/piyush-kumar-67190630a)
