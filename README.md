# 🏦 Bank Transaction Classifier

An NLP-powered multi-class text classification pipeline that turns raw, noisy bank transaction strings into structured budget categories.

**Categories:** `Food` · `Travel` · `Shopping` · `EMI` · `Investment`

## Overview

Bank transaction descriptions are messy — reference hashes, amount fields, and inconsistent formatting make them hard to use directly for budgeting or analytics. This project builds an end-to-end pipeline that:

1. Cleans raw transaction text (strips reference hashes, amount fields, punctuation, and stopwords)
2. Vectorizes the cleaned text with TF-IDF (unigrams + bigrams)
3. Trains and compares multiple classifiers
4. Picks the best-performing model and wraps it in a single `sklearn` pipeline for live inference on new transactions

Example input → output:

```
"POS DEBIT STRBUCKS #124 | Ref:a1b2c3d4 | Amount: INR 350.00"  →  Food
"NEFT CREDIT ZERODHA MF SIP | Ref:f9e8d7c6 | Amount: INR 5000.00"  →  Investment
"HDFC home loan EMI deduction | Ref:ab998877 | Amount: INR 22000.00"  →  EMI
```

## Dataset

| File | Rows | Description |
|---|---|---|
| `financial_transaction_train.csv` | 10,000 | Training set (`Transaction_Text`, `Label`) |
| `financial_transaction_test.csv` | 1,000 | Held-out test set |

Both sets are balanced across the five categories (~2,000 rows each in training).

## Pipeline

| Step | Detail |
|---|---|
| **Preprocessing** | Strip `Ref:` hashes, `Amount: INR ...` fields, punctuation, and digits; remove stopwords |
| **Vectorization** | TF-IDF, (1,2)-gram range, 8,000 max features, sublinear TF scaling |
| **Models compared** | Logistic Regression, Multinomial Naive Bayes, Linear SVM, Random Forest (5-fold cross-validation) |
| **Best model** | Logistic Regression (multinomial, `C=5`) |
| **Test accuracy** | ~99%+ across all five categories |
| **Error rate** | < 1%, mostly EMI ↔ Investment confusions |

### Most discriminative keywords per category

- **Food** — `swiggy`, `zomato`, `mcdonalds`, `dominos`
- **Travel** — `uber`, `ola`, `petrol`, `makemytrip`
- **Shopping** — `amazon`, `flipkart`, `myntra`, `reliance`
- **EMI** — `emi`, `loan`, `hdfc`, `bajaj`
- **Investment** — `sip`, `zerodha`, `mutual`, `nifty`

TF-IDF + Logistic Regression performs strongly here because merchant keywords survive text cleaning and are highly discriminative between categories.

## Repository contents

```
├── bank_transaction_classifier.ipynb   # Full analysis, EDA, modeling, and inference pipeline
├── financial_transaction_train.csv     # Training data (10,000 rows)
├── financial_transaction_test.csv      # Test data (1,000 rows)
└── ML_Lab_Project.pdf                  # Project write-up / report
```

The notebook is organized into 10 sections:

1. Data loading & initial inspection
2. Exploratory data analysis (class distribution, text length, transaction amounts)
3. NLP text preprocessing
4. TF-IDF feature engineering
5. Model training & comparison
6. Best-model deep dive (classification report, confusion matrix)
7. Feature importance (top TF-IDF coefficients per class)
8. Error analysis
9. Production pipeline & live inference on new transactions
10. Summary & key takeaways

## Getting started

### Requirements

```bash
pip install pandas numpy matplotlib seaborn scikit-learn wordcloud
```

### Run

1. Clone the repo:
   ```bash
   git clone https://github.com/shayanponnannamalchira/Bank_Transaction_Classifier.git
   cd Bank_Transaction_Classifier
   ```
2. Open `bank_transaction_classifier.ipynb` in Jupyter (or Google Colab) and run all cells. The CSV files are expected in the same directory as the notebook.

### Classifying your own transactions

The notebook builds an end-to-end `sklearn` `Pipeline` (cleaning → TF-IDF → classifier) that can be reused directly:

```python
new_transactions = [
    "POS DEBIT STRBUCKS #124 | Ref:a1b2c3d4 | Amount: INR 350.00",
    "Uber ride booking | Ref:11223344 | Amount: INR 250.50",
]

predictions = pipeline.predict(new_transactions)
```
