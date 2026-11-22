# Canadian Data & Analytics Job Market Intelligence

**Analyzing real Canadian job postings to understand hiring patterns, in-demand technical skills, skill combinations, and salary signals.**

**Python · Google Colab · Adzuna Jobs API · pandas · NumPy · Matplotlib · Seaborn · Streamlit (planned)**

> **Project status:** The data collection and analysis workflow is implemented in Google Colab. An interactive Streamlit dashboard is the next development phase and is **not yet deployed**. Findings depend on the date and coverage of the dataset actually collected; this README does not present example numbers as verified market results.

## Overview

Job seekers often encounter conflicting advice about which skills are most useful for data and analytics careers. Lists of popular technologies rarely explain *which roles* request those skills, *which skills appear together*, or *how much evidence supports the claims*.

This project explores those questions using job advertisements collected through the **Adzuna Jobs API for Canada**. It implements a reproducible workflow for collecting, cleaning, validating, and analyzing job-posting data, then prepares aggregated outputs for an interactive dashboard.

Rather than attempting to predict whether an individual will get hired, the project focuses on **making hiring-market information more transparent**. For example, someone considering Data Analyst and Data Engineer roles should be able to compare the technologies mentioned in each category, inspect the sample sizes, and understand the limitations before drawing conclusions.

### Objectives

- Build an end-to-end, API-based data acquisition and analysis workflow.
- Evaluate data quality before interpreting the results.
- Identify differences in observed skill mentions across analytics and ML job roles.
- Examine which technologies are mentioned together in job descriptions.
- Explore geographic, employer, work-arrangement, and salary patterns where the available data supports comparison.
- Communicate findings through reproducible charts, documented summary tables, and a future public dashboard.

**Scope:** Exploratory job-market intelligence and visualization. A personalized **Skill Investment Decision Engine is not part of this project**.

## Research questions

| ID | Research question | Analysis / expected output |
|---|---|---|
| **Q1** | How complete and reliable is the collected job-posting dataset? | Missing-value profile, duplicate counts, description lengths, API coverage, salary availability |
| **Q2** | Which job roles, employers, and Canadian locations appear in the collected sample? | Role distribution, company rankings, location breakdowns, work-arrangement mentions |
| **Q3** | Which technical skills appear most frequently in job descriptions, and how does this vary by role? | Overall skill prevalence, role-specific skill rankings, comparison heatmap |
| **Q4** | Which technical skills tend to be mentioned together? | Co-mention counts, pair support, conditional co-mention rates, lift |
| **Q5** | What do the available salary fields suggest about different roles and skills? | Salary-data coverage and cautious within-role / between-role descriptive comparisons |
| **Q6** | How can these findings help someone research a career path or skill set? | Interpreted charts, role comparisons, and evidence-backed takeaways, **not** automated learning recommendations |

## Roles covered

The Adzuna collection pipeline searches for seven related terms:

1. Data Analyst
2. Business Intelligence Analyst
3. Data Scientist
4. Data Engineer
5. Machine Learning Engineer
6. Business Analyst
7. Reporting Analyst

**Search term and actual job role are not assumed to be the same.** A posting returned for a search may have a different title. The pipeline uses title-based matching to create a `normalized_role` field and retains an **Other / Ambiguous** category when a title cannot be confidently classified.

## Data source and collection

**Source:** [Adzuna Jobs API](https://developer.adzuna.com/)  
**Geographic scope:** Canada  
**Collection method:** Python `requests` over the Adzuna REST API  
**Default collection setting:** 3 pages × up to 50 results per search term (configurable)

The collection captures fields such as:

| Field | Purpose |
|---|---|
| Job ID and title | Identify postings and classify roles |
| Company and location | Explore employer and geographic patterns |
| Description | Detect technical skill mentions |
| Salary minimum, maximum, and prediction flag | Assess salary coverage and explore possible ranges |
| Posting timestamp | Describe when an advertisement was created |
| Search keyword and collection timestamp | Audit how the sample was acquired |
| Original job URL | Preserve the source reference in the private working dataset |

The code records provider-reported result counts, retrieved records, completed pages, and whether a search hit its configured collection cap. Searches can overlap, so the total number of API results is **not** the same as the number of unique vacancies.

**Terminology:** This is API-based job-posting collection, not direct scraping of LinkedIn pages. The project should not be described as a LinkedIn scraper.

## Methodology

```text
Adzuna REST API or existing raw CSV
                |
                v
      Collection coverage audit
                |
                v
     Data cleaning and deduplication
                |
                v
 Title-based role + location normalization
                |
                v
  Rule-based technical skill extraction
                |
                v
  Data quality / manual validation checks
                |
                v
   Exploratory analyses and visualizations
                |
                v
       Aggregated CSVs + findings.md
                |
                v
    Streamlit dashboard (next phase)
```

### 1. Data quality and preprocessing

Before running the main analyses, the notebook checks:

- Duplicate or missing job IDs, missing fields, and empty descriptions.
- Description length, including descriptions shorter than 200 characters as a **diagnostic flag**, not proof of truncation.
- Salary-field completeness and the proportion of postings with enough information for cautious numeric summaries.
- Collection caps and differences between API result estimates and the actually retrieved sample.

The cleaning step normalizes text, timestamps, and numeric fields; standardizes selected employer-name variants; extracts conservative city/province labels; and deduplicates by job ID (or a fallback signature when no ID is available). It also retains which searches matched a posting so overlapping queries are not mistaken for separate jobs.

Locations with insufficient detail remain **Unknown**. An unspecified city does **not** mean that a job is remote. Work arrangements are categorized only when relevant wording is detected, otherwise **Unknown**.

### 2. Technical skill extraction

The notebook applies a curated, case-insensitive regular-expression dictionary to the **description text**, not the search query or job title. The dictionary covers areas such as:

| Area | Example skills |
|---|---|
| Programming and analysis | SQL, Python, R, Java, Scala, Excel, Statistics |
| BI and visualization | Power BI, Tableau, Looker, DAX, Power Query |
| Data platforms | BigQuery, Snowflake, Redshift, Databricks |
| Cloud and engineering | AWS, Azure, GCP, Spark, Airflow, dbt, Kafka |
| ML and development | scikit-learn, TensorFlow, PyTorch, Docker, Kubernetes, Git |

Aliases are included where useful (for example, `PowerBI` and `Power BI`). Ambiguous short terms such as **R** are handled conservatively.

The primary metric is **observed skill-mention prevalence**:

```text
Skill mention rate (%) =
  100 × postings mentioning the skill
        / postings with nonempty descriptions
```

For role-specific results, both numerator and denominator are restricted to the selected normalized role. One posting can mention several skills, so percentages do not add up to 100%.

**Interpretation:** These rates describe keyword matches in the available text. They do not establish the percentage of Canadian employers that require a particular skill. Adzuna descriptions may be shortened, and a missing mention is not evidence that a skill is unnecessary.

### 3. Manual validation

The notebook generates a private labeling sheet at `data/validation/skill_labels.csv` using a sample of up to 60 postings. A reviewer can record the true skills identified in each excerpt and compare them with the automated matches.

Once labels are completed, the notebook can calculate **precision, recall, and F1-score**. Until that step has actually been completed, skill extraction should be described as **not yet manually validated**. No validation scores are assumed in this README.

### 4. Skill co-occurrence analysis

For skills **A** and **B**, the analysis measures:

- **Co-mentions:** Number of usable descriptions mentioning both skills.
- **Pair support:** Percentage of usable descriptions mentioning both.
- **Confidence:** Share of postings mentioning A that also mention B (and vice versa).
- **Lift:** How frequently the pair appears together relative to independence within the analyzed sample.

This helps reveal common **observed technology combinations**. For example, the dashboard could let users inspect SQL + Python or SQL + Power BI, provided the collected data contains enough supporting observations.

Co-mentions are associations in text, not proof that employers require both technologies together. Rare pairs can have unstable lift values.

### 5. Geographic, company, and role analysis

The notebook produces distributions of normalized roles, city-like locations, top employers, and a company-by-role table. These describe the **retrieved sample**, not a ranking of national vacancy totals; many searches can hit the configured page cap.

### 6. Salary exploration

The pipeline records salary availability and builds exploratory comparisons using rows with plausible **annual-like numeric ranges** (both bounds present, ordered, and between 10,000 and 500,000).

That filter does **not** verify currency, pay period, whether amounts are employer-posted or provider-predicted, or comparability across seniority and regions. The notebook suppresses group medians with too few eligible postings and reports sample coverage alongside results.

Salary differences are **descriptive associations**, not estimated skill premiums or causal effects.

## Analysis and visual outputs

The Colab workflow produces visualizations for:

- Collection completeness and other data-quality checks.
- Distribution of title-classified roles.
- Commonly occurring skills across available descriptions.
- Skill-mention heatmap across roles.
- Frequent technical skill pairs.
- Exploratory salary-range midpoint comparisons.

Actual insights and charts depend on the dataset collected during the run. The notebook also writes `outputs/findings.md` to summarize observed counts and provide space for interpretation. Before publication, the findings should be reviewed and supplemented with clear **observation → interpretation → implication** statements.

## Interactive dashboard — planned

The next phase is a **Streamlit dashboard** that makes the analysis easy for recruiters, students, and job seekers to explore without running a notebook.

| Page | What visitors will be able to do |
|---|---|
| **Market Overview** | Explore sampled job postings by role, city, employer, and work-arrangement mention |
| **Skill Demand Explorer** | Filter by role and compare skill-mention percentages, counts, and sample sizes |
| **Skill Combinations** | Explore frequently mentioned skill pairs with support, confidence, and lift |
| **Salary Explorer** | Inspect available salary ranges, coverage, and cautious role comparisons |
| **Methodology & Data Quality** | Review collection dates, limitations, extraction methodology, and validation status |

**Planned dashboard controls:** Role and location filters, skill comparison selections, visible sample-size indicators, chart downloads, and clear data-quality warnings.

The dashboard will read **aggregated output tables from Colab**, not call the Adzuna API for each visitor. This separates private collection credentials and raw job descriptions from the public interface.

**Dashboard URL:** To be added after deployment. No live application is claimed yet.

## Run the analysis in Google Colab

1. Open [Google Colab](https://colab.research.google.com/).
2. Select **File → Upload notebook** and upload `Job_Market_Analysis_Colab.ipynb`.
3. Use a standard **Python 3 / CPU** runtime. No GPU is required.
4. Run the setup cells. The notebook installs its Python dependencies and writes the reusable analysis module automatically.
5. To collect fresh data, add `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` through **Colab Secrets** (and grant notebook access). If Secrets are not available, the notebook supports hidden credential prompts.
6. Run the remaining cells in order or use **Runtime → Run all**.
7. Review the charts, generated summary files, data-quality results, and findings document.

**Reuse existing data:** To import `job_postings_raw.csv`, set `UPLOAD_EXISTING_CSV = True` in the designated cell, upload the file, and run the notebook. With `FORCE_REFRESH = False`, an existing cached dataset is reused where available.

**Save results:** By default, `SAVE_TO_DRIVE = True` mounts Google Drive and saves the workspace under:

```text
MyDrive/Canadian_Job_Market_Intelligence/
```

Set `SAVE_TO_DRIVE = False` if temporary Colab storage is preferred. Outputs in temporary storage will be lost when the runtime resets unless downloaded.

## Project files and generated outputs

The **Colab notebook is the source of truth** for the current phase. It creates its reusable module and working directories on execution.

```text
Job_Market_Analysis_Colab.ipynb   # Main notebook (upload this to Colab)
README.md                         # Project overview and instructions

# Generated during execution in Google Drive or /content:
Canadian_Job_Market_Intelligence/
├── src/
│   └── market_intelligence.py    # Reusable collection and analysis functions
├── data/
│   ├── raw/                      # Raw job-posting snapshot (private)
│   ├── processed/                # Cleaned postings (private)
│   └── validation/               # Manual skill-label sheet (private)
└── outputs/
    ├── tables/                   # Aggregated CSVs for analysis/dashboard
    ├── figures/                  # Saved charts
    └── findings.md               # Generated findings draft

# Planned when the dashboard is built:
app/
└── dashboard.py                  # Streamlit UI (not yet implemented here)
```

Notable generated summary tables include:

| File | Content |
|---|---|
| `data_quality.csv` | Missingness by field |
| `collection_coverage.csv` | API query counts and sampling caps |
| `role_distribution.csv` | Normalized-role distribution |
| `city_distribution.csv` | Postings by city-like location |
| `top_companies.csv` / `company_role.csv` | Employer counts and employer-role breakdown |
| `work_arrangement.csv` | Explicitly detected work-arrangement mentions |
| `skills_summary.csv` | Overall observed skill mentions |
| `skills_by_role.csv` | Skill prevalence by normalized role |
| `skill_pairs.csv` / `skill_pairs_by_role.csv` | Co-mention statistics |
| `salary_by_role.csv` / `salary_by_skill_within_role.csv` | Exploratory salary comparisons |
| `skill_validation_metrics.csv` | Validation statistics **if manually labeled** |

**Privacy and publishing:** Keep raw/processed descriptions, source URLs, credentials, and manual labeling excerpts private. Publish only reviewed aggregate outputs and permissible derived charts, in accordance with applicable API terms.

## Limitations

1. **Query- and page-limited sample.** Collected advertisements are not a representative census of Canadian job openings, especially when a query reaches the configured result cap.
2. **Incomplete descriptions.** Short snippets can undercount skills; missing matches do not necessarily mean missing requirements.
3. **Rule-based classification and extraction.** Title patterns and regex can miss variants or assign incorrect labels. Manual review remains important.
4. **Geographic uncertainty.** A listed region may not identify a precise city, and location missingness does not imply remote work.
5. **Salary uncertainty.** Many postings lack usable ranges; some amounts may be modeled or use unknown pay periods. Comparisons may be confounded by role, seniority, employer, and region.
6. **Snapshot, not trend.** One collection cannot establish whether skill demand is rising or falling. Time-series claims require repeated, consistently collected snapshots.
7. **Association is not causation.** Skill frequency, co-mentions, and salary differences do not establish the career payoff of learning a particular tool.

## Next steps

- [ ] Complete manual review of sampled descriptions and report actual extraction precision, recall, and F1.
- [ ] Manually audit a sample of normalized role assignments.
- [ ] Review `outputs/findings.md` and publish at least 3–5 reproducible, sample-qualified insights with charts.
- [ ] Build the Streamlit dashboard from the aggregated Colab outputs.
- [ ] Deploy the dashboard and add its public URL and screenshots here.
- [ ] If useful, collect comparable snapshots over time and implement carefully defined trend analysis.

## What this project demonstrates

- **Data acquisition:** REST API ingestion, credentials handling, pagination, and collection logging.
- **Data engineering:** Cleaning, deduplication, normalization, reproducible exports, and privacy-aware storage.
- **Data analysis:** Exploratory analysis, conditional percentages, association metrics, and coverage-aware salary summaries.
- **Data quality:** Missingness audits, sampling caveats, validation templates, and conservative interpretation.
- **Data communication:** Visualizations, methodology documentation, and a public dashboard in development.

---

**Project focus:** Understand the Canadian data and analytics job market through transparent analysis of real job-advertisement data, then make the results accessible through an interactive dashboard.

*Data provider: [Adzuna](https://www.adzuna.ca/). This is an independent portfolio project, not an official Adzuna market report.*
