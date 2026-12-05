# Mobile-clinic-model
A machine learning pipeline that predicts whether **artisanal and small-scale gold miners (ASM)**, sex workers, and host community members will access MSF's mobile clinic services within a 12-month window — and outputs a **prioritised outreach worklist** for field teams to target those least likely to seek care.

Inspired by the **MSF Gwanda (Zimbabwe)** mobile clinic project model.

## 🎯 Problem Statement

Mobile clinics exist to reach people who cannot come to fixed health facilities — miners in remote pits, highly mobile sex workers, and host communities in hard-to-reach areas. But existence of a service is not the same as access to it. Even with 39 service sites and rising service volume, MSF's own evaluation of the Gwanda project noted that sex workers and miners in the most remote areas remain under-served**, and chronic-disease continuity is weak.

The operational question is not "should we run mobile clinics?" but "which specific people and groups are we still missing, and how do we reach them before they get sicker?"

Goal: Build a calibrated classifier that flags individuals at high risk of non-access, so that limited NGO resources (fuel, peer educators, transport, SMS reminders) are deployed where they will change outcomes.

📂 Dataset

File: `gwanda_service_access.csv` — 3,000 simulated records (one per eligible person per 12-month window), calibrated to published MSF Gwanda project parameters.

| Group | Columns |

| Demographics| `population_group` (Miner / Host community / Sex worker), `sex`, `age` |
| Geography & mobility | `distance_to_site_km`, `highly_mobile`, `mine_type` |
| Clinical profile | `hiv_positive`, `silicosis`, `tb_current`, `resp_symptoms`, `sti_symptoms`, `mental_health_flag`, `ever_tested_hiv` |
| Prior engagement| `prior_msf_contacts_12m` |
| Target| `accessed_any_service` (1 = accessed any MSF service in window) |
| Secondary targets| `n_visits`, `used_hiv_test`, `used_tb_screen`, `used_sti_screen`, `used_mental_health` |

Baseline access rate: 35.2% (i.e., ~65% of the catchment was *not* reached in the 12-month window — a realistic reflection of the mobile-clinic coverage gap).

📌 Data provenance (important for defensibility)

This is synthetic data calibrated against published MSF parameters — not raw MSF operational records. The calibration anchors:

| Dataset parameter | Published MSF / study figure |

| Population mix: Miner 58%, Host 36%, Sex worker 6% | MSF Gwanda evaluation: "Miners 58%, host community 36%" |
| 3,000-person catchment × ~4 windows ≈ 12,000 | "12,078 people served in 2024" |
| HIV prevalence 23.5% (miners) | 2021 Zimbabwe ASGM study |
| Silicosis 11.2% (22% underground) | 2021 Zimbabwe ASGM study |
| TB 4.0% baseline | 2021 Zimbabwe ASGM study |
| Under-service of remote miners & sex workers | MSF Gwanda evaluation |
| Weak chronic-care continuity | MSF Gwanda evaluation |

> This data must not be used for real clinical or operational decisions.** It is designed to develop and validate the analytical pipeline before real MSF data (available through MSF's Data Sharing Policy) can be substituted.

🛠️ Methodology
1. Feature Engineering
| Feature | Logic |
| `is_remote` | Distance > 25 km |
| `distance_bucket` | Near (<10km) / Moderate (10–25) / Far (25–50) / Remote (>50) |
| `high_clinical_need` | HIV+ OR silicosis OR current TB |
| `has_symptoms` | Respiratory OR STI symptoms |
| `is_highly_vulnerable` | Highly mobile AND (Miner OR Sex worker) |

2. Preprocessing (`ColumnTransformer` + `Pipeline`)
- Numeric: StandardScaler
- Categorical: OneHotEncoder (handle_unknown="ignore")
- Fully reproducible — no manual preprocessing needed at scoring time

3. Class Imbalance Handling
- **SMOTE** inside an `imblearn` Pipeline (training folds only — no leakage)
- `class_weight="balanced"` on both models

4. Models Compared
| Model | Configuration |
| Logistic Regression | `max_iter=2000`, balanced class weights |
Random Forest| 400 trees, `min_samples_leaf=3`, `balanced_subsample` |

5. Evaluation Strategy
- Stratified 80/20 train-test split
- 5-fold stratified cross-validation
- ROC-AUC, PR-AUC, Brier score (accuracy is misleading under imbalance)
- Isotonic calibration for operational probability interpretation
- Permutation importance for model-agnostic feature attribution

📊 Results

Test-set performance
| Model | ROC-AUC | PR-AUC | Brier (raw) |

| Logistic Regression ⭐ | 0.739 | 0.591 | 0.208 |
| Random Forest | 0.718 | 0.556 | 0.203 |

Cross-validation (5-fold ROC-AUC)
| Model | ROC-AUC |

| Logistic Regression ⭐ | 0.716 ± 0.012|
| Random Forest | 0.691 ± 0.012 |

Selected model: Logistic Regression (highest CV ROC-AUC).

Calibration
Isotonic calibration improved the Brier score from 0.208 → 0.194 — probabilities are now directly usable in an operational worklist.

🎯 Outreach Worklist — The Operational Layer

The `generate_outreach_worklist()` function translates model probabilities into field-ready actions:

| Non-access risk | Priority | Recommended action |

| ≥ 0.70 | Critical Outreach | Immediate home visit / peer navigator deployment |
| 0.50–0.70 | High Priority | Include in next mobile clinic route + SMS reminder |
| 0.30–0.50 | Medium Priority | Community health worker phone call |
| < 0.30 | Routine | Standard clinic invitation |

Example worklist output

| population_group | distance_to_site_km | non_access_risk | priority | action |

| Miner | 68.2 | 0.89 | Critical Outreach | Immediate home visit / peer navigator deployment |
| Sex worker | 34.1 | 0.76 | Critical Outreach | Immediate home visit / peer navigator deployment |
| Miner | 41.5 | 0.63 | High Priority | Include in next mobile clinic route + SMS reminder |
| Host community | 22.8 | 0.44 | Medium Priority | Community health worker phone call |

This is the layer that turns a model into a mobile clinic routing decision: which settlement to drive to next week, which peer educator to deploy, and which individuals to call before the truck arrives.

🚀 Quick Start

Installation
```bash
git clone https://github.com/<your-username>/gwanda-service-access.git
cd gwanda-service-access
pip install pandas numpy scikit-learn imbalanced-learn matplotlib seaborn joblib
