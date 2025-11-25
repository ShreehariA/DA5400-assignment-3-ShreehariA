# Spam Classifier - Simple Usage

## Main Script: `spam_classifier.py`

This is the **single, unified script** that does everything:
1. Trains the Naive Bayes classifier on the dataset
2. Evaluates the model performance
3. Predicts spam/ham for all emails in the `test/` folder

## How to Run

Simply execute:
```bash
python spam_classifier.py
```

That's it! No need for separate training or model files.

## What It Does

The script will:
1. **Load training data** from `src/data/easy_ham/` and `src/data/spam_2/`
2. **Train** the Naive Bayes classifier (takes ~10-15 seconds)
3. **Evaluate** on test set and show accuracy metrics
4. **Predict** on all `email*.txt` files in the `test/` folder
5. **Print results** in the format: `emailX.txt: 0 (Non-Spam)` or `emailX.txt: 1 (Spam)`

## Example Output

```
============================================================
SPAM CLASSIFIER
============================================================

[1/3] LOADING AND TRAINING MODEL...
------------------------------------------------------------
Loading Ham from .../easy_ham...
Found 2551 files in ham directory.
Loading Spam from .../spam_2...
Found 1397 files in spam directory.
Total data: 3947
Train size: 3157
Test size: 790
Training Naive Bayes Classifier...
Vocabulary size: 44730

[2/3] EVALUATING MODEL...
------------------------------------------------------------
Evaluating...
Accuracy: 0.9886
Precision: 0.9964
Recall: 0.9722
F1 Score: 0.9842

[3/3] PREDICTING TEST EMAILS...
------------------------------------------------------------

Found 10 email(s) to classify

============================================================
PREDICTIONS
============================================================
email1.txt: 1 (Spam)
email2.txt: 0 (Non-Spam)
email3.txt: 1 (Spam)
...
============================================================

DONE!
```

## Test Folder

Place your test emails in the `test/` folder with filenames:
- `email1.txt`
- `email2.txt`
- `email3.txt`
- etc.

## Performance

- **Accuracy**: ~98.8%
- **Precision**: ~99.6%
- **Recall**: ~97.2%
- **F1 Score**: ~98.4%

## Implementation

- **Algorithm**: Naive Bayes (coded from scratch)
- **Features**: Bag of Words
- **Smoothing**: Laplace (add-1)
- **Dataset**: SpamAssassin Public Corpus (3,947 emails)
