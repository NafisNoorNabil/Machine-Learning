# Canadian Data & Analytics Job Market Intelligence

A data analysis project that uses real Canadian job advertisements to explore hiring patterns, technical skills, skill combinations and salary information.

**Python · pandas · NumPy · Matplotlib · Seaborn · REST API · Google Colab**

## Why this project?

Students and job seekers often receive conflicting advice about which skills to learn. This project brings job-posting data into one place so they can compare roles, see which skills are mentioned together and understand where the available evidence is limited.

The goal is to make career research more data-driven, not to predict hiring outcomes or recommend a personalized learning path.

## Results from the first collection

The original notebook's previous run collected data on **November 22, 2026 (UTC)** through the Adzuna Jobs API.

| Metric | Result |
| :---- | ----: |
| Raw job records | 1,014 |
| Unique postings after cleaning | 993 |
| Duplicate job IDs removed | 21 |
| Titles classified into target roles | 781 (78.7%) |
| Postings with plausible salary ranges | 367 (37.0%) |
| Searches reaching the collection limit | 6 of 7 |

### What the analysis found

- **Role-specific skills:** SQL appeared in 9 of 147 Data Analyst descriptions (6.1%) and 16 of 144 Data Engineer descriptions (11.1%). Power BI appeared in 9 of 47 Reporting Analyst descriptions (19.1%).  
- **Skill combinations:** SQL and Python were mentioned together in 12 of 993 descriptions (1.2%), the most frequent observed pair in this sample.  
- **Salary coverage:** Only 367 of 993 postings passed the numeric salary-range filter. There was not enough data to compare salary by skill within the Data Analyst role using the project's minimum sample size.

These are **observed keyword mentions in available descriptions**, not national skill requirements. The median raw description length was 500 characters, six searches reached their cap, and manual validation was still pending. The results above come from the saved original run; the two-notebook workflow can reproduce the analysis using the original CSV or a new collection.

## What the project analyzes

| Analysis | Questions answered |
| :---- | :---- |
| Data quality | Are records duplicated or incomplete? How much data was retrieved? |
| Job market overview | Which roles, employers, locations and work arrangements appear in the sample? |
| Skill mentions | Which tools and technologies appear in descriptions, overall and by role? |
| Skill combinations | Which skills are mentioned together, and how often? |
| Salary exploration | How much salary information is available, and what comparisons does it support? |
| Role comparison | How do technical skill profiles differ across roles? |

### Roles covered

Data Analyst, Business Intelligence Analyst, Data Scientist, Data Engineer, Machine Learning Engineer, Business Analyst and Reporting Analyst. Titles outside these categories or matching multiple categories are labeled **Other / Ambiguous**.

## How it works

```
 Adzuna data collection
              ↓
 Raw CSV + collection coverage log
              ↓
 Job market analysis
              ↓
    Data quality checks
              ↓
 Cleaning and classification
              ↓
   Technical skill extraction
              ↓
    Analysis and visualization
              ↓
 CSV tables, charts and findings
              ↓
    Tableau Dashboard
```

Collect data: Use the [Adzuna Jobs API](https://developer.adzuna.com/) to collect Canadian job ads. The default is three pages of up to 50 results for each of seven search terms. Save a coverage log and reuse cached data when possible.

1. **Clean and validate:** Check missing fields, remove duplicates, classify actual job titles and normalize company and location information. Keep ambiguous records instead of forcing a label.  
2. **Extract skills:** Match 34 technical skills and aliases in job descriptions using regular expressions. Calculate mention rates using nonempty descriptions as the denominator. A private manual labeling sheet supports precision, recall and F1 evaluation once reviewed.  
3. **Analyze:** Compare roles, skills, employers and locations. Calculate co-mention counts, support, confidence and lift for skill pairs. Explore salary midpoints only for plausible ranges and groups with enough observations.  
4. **Export:** Save aggregate CSVs, charts and a findings report for review and future dashboard development.

## Run the project

Open both notebooks in [Google Colab](https://colab.research.google.com/) using a standard CPU runtime.

### Step 1 — Collect data

Open [`01_Adzuna_Data_Collection.ipynb`](http://01_Adzuna_Data_Collection.ipynb).

1. Add `ADZUNA_APP_ID` and `ADZUNA_APP_KEY` in Colab Secrets and grant notebook access. Hidden prompts are also supported.  
2. Run the cells to collect and save `job_postings_raw.csv` and `collection_coverage.csv`.  
3. By default, both CSVs are saved to Google Drive and reused on future runs. Set `FORCE_REFRESH = True` to collect fresh data.

### Step 2 — Analyze the data

Open [`02_Job_Market_Analysis.ipynb`](http://02_Job_Market_Analysis.ipynb).

1. Run the setup and load-data cells. The notebook reads the CSVs from the same Google Drive project folder.  
2. Run the remaining cells to clean the data, analyze skills and salaries, generate charts and export findings.

**No API credentials or API calls are needed in notebook 02\.** If you already have the raw CSV, skip notebook 01\. Set `UPLOAD_EXISTING_CSV = True` to upload the raw CSV and, if available, its coverage log. Without the log, API coverage statistics are marked unknown.

**Without Google Drive:** Set `SAVE_TO_DRIVE = False` in both notebooks. Download both CSVs from notebook 01, then upload them in notebook 02\. Download the analysis outputs before ending the Colab runtime.

**Analysis settings:** Change `FOCUS_ROLE` to select a role-specific drill-down or `MIN_SALARY_GROUP` to adjust the minimum number of eligible postings for salary comparisons. The full analysis covers all seven roles and the ambiguous category.

## Project structure

```
01_Adzuna_Data_Collection.ipynb  # API collection and CSV export
02_Job_Market_Analysis.ipynb     # Cleaning, analysis and visualization
README.md                       # Project overview and instructions

# Created when the notebooks run:
Canadian_Job_Market_Intelligence/
├── data/
│   ├── raw/                    # Private source data
│   │   ├── job_postings_raw.csv
│   │   └── collection_coverage.csv
│   ├── processed/              # Private cleaned data
│   └── validation/             # Private manual labeling sheet
└── outputs/
    ├── tables/                 # Aggregate CSV files
    ├── figures/                # Saved visualizations
    └── findings.md             # Generated summary of results
```

The two notebooks share CSV files, not Python variables or a separate module. You can rerun the analysis independently of data collection. Review aggregate outputs and the provider's terms before publishing. Keep API keys, raw and cleaned descriptions, source URLs and manual validation excerpts private.

## Limitations

- Search results are capped and can overlap; the sample is not a census of the Canadian job market.  
- Descriptions may be shortened. Missing keywords do not prove that a skill is unnecessary. Rule-based skill extraction and role classification still need manual review.  
- Locations can be approximate. Unknown location or work arrangement does not imply remote work.  
- Salary ranges are exploratory: pay period, currency, predictions and seniority may be uncertain. Differences are not causal salary premiums.  
- A single snapshot cannot establish changes in demand over time.

&nbsp;

*Data source: [Adzuna Canada](https://www.adzuna.ca/). Independent portfolio project; not an official Adzuna market report.*