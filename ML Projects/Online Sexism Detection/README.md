# Detecting Online Sexism in Text

A model-comparison project on the [EDOS (Explainable Detection of Online Sexism)](https://github.com/rewire-online/edos) dataset — 14,000 labeled Reddit/Gab posts, binary task: sexist vs. not sexist.

## What this project demonstrates
- Correct evaluation methodology on imbalanced text data: stratified train/dev/test split performed **before** any class-imbalance handling, so the test set reflects the real-world (~76/24) class distribution instead of an artificially balanced one.
- Macro-F1 as the primary metric (not accuracy alone), because accuracy is misleading when one class dominates.
- A fair, apples-to-apples comparison of four approaches: TF-IDF + Logistic Regression, TF-IDF + Random Forest, TF-IDF + Naive Bayes, and a Bidirectional LSTM.
- Honest reporting: the linear baseline actually beats the neural network in this run, and the write-up explains why, rather than assuming deep learning "should" win.

## Results (held-out test set, natural class distribution)

| Model | Accuracy | Macro-F1 |
|---|---|---|
| TF-IDF + Logistic Regression | 0.79 | **0.72** |
| Bidirectional LSTM | 0.77 | 0.71 |
| TF-IDF + Random Forest | 0.83 | 0.69 |
| TF-IDF + Naive Bayes | 0.77 | 0.48 |

## Setup
```bash
pip install -r requirements.txt
```
Download `train_all_tasks.csv` from the [EDOS repository](https://github.com/rewire-online/edos) (or Kaggle mirror) and place it alongside the notebook.

## Run
Open `Online_Sexism_Detection.ipynb` and run all cells (or view the pre-executed version with outputs already saved).

## Project structure
- `Online_Sexism_Detection.ipynb` — full analysis: EDA, cleaning, modeling, evaluation, inference demo
- `requirements.txt` — pinned dependencies

## Limitations & next steps
- No pretrained embeddings or transformer model yet (see notebook's final section for a fuller discussion) — a fine-tuned DistilBERT is the natural next step and would likely give the deep learning approach a clearer edge.
- Results vary slightly run-to-run due to neural network initialization randomness; a more rigorous version would average over multiple seeds.
