# NeoRisk: Maternal–Newborn Care-Continuum Analytics & Neonatal Mortality Risk Stratification (Nigeria, 2003–2024)

## This is my Undergraduate project defended and submitted to Department of Data Science, Miva Open University in 2026 but with an addition of Service-Delivery & Operation Dashboard to address structural barriers.

An end-to-end epidemiological machine learning pipeline, health-equity analytics, and executive healthcare operations dashboard analyzing **126,363 live births** across five waves of the **Nigeria Demographic and Health Surveys (NDHS: 2003, 2008, 2013, 2018, and 2024)**.

This repository supports two complementary outputs:
1. **Prospective Clinical & Community Triage Modeling:** Leakage-controlled risk stratification models trained on 2003–2018 cohorts ($n = 99,007$) and prospectively validated on the 2024 NDHS cohort ($n = 27,356$) using survey-weighted evaluation metrics with a Clinical & CHW Risk-Stratification App named NeoRisk Nigeria hosted on Hugging Face Spaces; (https://huggingface.co/spaces/jideib/neorisk-nigeria) — Interactive pre-delivery neonatal mortality risk screening calculator powered by the calibrated Random Forest pipeline.

2. **Service-Delivery & Operations Dashboard (Power BI + Streamlit):** Interactive monitoring of maternal–newborn care-continuum drop-offs, regional health equity gaps, structural access barriers, and What-If intervention scenarios. `app.py` (mirrors `powerbi/NeoRisk_Operations_Dashboard.pbix`) — Executive multi-region funnel analytics, structural access bottlenecks, and DAX-style What-If intervention simulations.

---

## Key Empirical Findings (2003–2024)

* **The 2024 Service-Delivery Paradox:** Between the 2003–2018 pooled baseline and 2024, **Skilled Birth Attendance rose by +9.24 percentage points** ($40.28\% \rightarrow 49.52\%$) and **Facility Delivery rose by +5.62 pp** ($36.82\% \rightarrow 42.44\%$), yet survey-weighted **Neonatal Mortality edged up from 39.22 to 41.16 per 1,000 live births** while **ANC 4+ coverage stagnated** ($53.39\% \rightarrow 53.51\%$) and **Full Continuum Completion stood at just 6.0%** in 2024 due to severe postnatal care drop-off ($16.0\%$).
* **Leakage-Controlled Tiered Discrimination (2024 Prospective Test Set):**
  * **Tier 1 (Pre-Delivery Core, 19 vars):** $\text{ROC-AUC} = 0.6473$, $\text{PR-AUC} = 0.0877$, $\text{Brier} = 0.0388$
  * **Tier 2 (+ Perceived Birth Size & Weighed-at-Birth, 21 vars):** $\text{ROC-AUC} = 0.6639$, $\text{PR-AUC} = 0.0876$, $\text{Brier} = 0.0387$
  * **Tier 3 (+ Intrapartum Care & Structural Barriers, 25 vars):** $\text{ROC-AUC} = 0.6783$, $\text{PR-AUC} = 0.0937$, $\text{Brier} = 0.0386$
* **Health Equity & High-Burden Alignment:** Discrimination is strongest in **Rural settings** ($\text{ROC-AUC} = 0.6577$, $\text{PR-AUC} = 0.0935$, $\text{NMR} = 44.58/1,000$) and high-burden northern geopolitical zones ($\text{North Central ROC-AUC} = 0.6702$, $\text{PR-AUC} = 0.1158$), supporting community health worker (CHW) triage in underserved areas.
* **Counterfactual Policy Insight:** Simulating universal ANC 4+ coverage on 2024 last births reduces predicted NMR by only **$-0.17$ per 1,000** ($27.35 \rightarrow 27.18$) when delivery and postnatal care gaps remain unchanged—underscoring the need for integrated continuum-of-care interventions rather than isolated antenatal visit targets.

---

## Repository Structure

```text
## Repository Structure

```text
neorisk_nigeria/
├── .gitignore          # Excludes data/raw/, data/processed/, and cache files
├── README.md           # Project overview, key findings & deployment links
├── requirements.txt    # Python dependencies
├── src/                # Data engineering, diagnostics, ablation & equity scripts
├── notebooks/          # Exploratory & stage-1 modeling notebooks
├── data/               # Aggregated BI KPIs (data/bi/) & diagnostic tables (data/docs/)
├── results/            # Evaluation metrics & 300-DPI figures (results/figures/)
├── hugging_face_spaces # Serialized Random Forest pipelines & feature schema for neorisk app deployment
├── streamlit/          # Interactive KPI dashboard web mirror (streamlit/app.py)
└── powerbi/            # Native Power BI (.pbix) report & executive PDF brief
```

*(Note: Raw NDHS `.dta` microdata files and individual-level `.parquet` datasets are excluded via `.gitignore` in accordance with The DHS Program data-use terms.)*

---

## Quickstart & Local Execution

### 1. Install Dependencies
```bash
pip install -r requirements.txt
```

### 2. Launch the Interactive Service-Delivery Dashboard
```bash
streamlit run app.py
```

### 3. Re-run Manuscript Ablation & Equity Audits (Requires Authorized NDHS Files)
Place the authorized Nigeria DHS Birth Recode (`NGBR*.DTA`) files in `data/raw/`, build the processed datasets, and run:
```bash
python src/build_dataset.py
python src/build_continuum_extension.py
python src/export_dashboard_and_paper_table.py
python src/run_journal_analyses.py
```

---

## Data Governance & Citation

* **Data Source:** National Population Commission (NPC) [Nigeria] and ICF. *Nigeria Demographic and Health Surveys (2003, 2008, 2013, 2018, 2024)*. Rockville, Maryland, USA: NPC and ICF.
* **Privacy:** All files committed under `data/bi/` and `data/docs/` contain strictly aggregated, survey-weighted population indicators with zero respondent-level identifiers.
