# Logistic Regression vs Random Forest for Mobile Money Fraud Detection (PaySim)

Code and results for the paper *Comparing Machine Learning Methods for Mobile Money Fraud Detection* (Student Research Challenge 2026).

**Author:** Byron Bafana Magagula

## What this project does

The experiment compares Logistic Regression and Random Forest for finding fraudulent transactions in the PaySim mobile-money dataset. Both models are trained on earlier transactions (time steps 1 to 355) and tested on later ones (steps 356 to 743), instead of using a random split. The models are compared using precision, recall, F1 score, precision-recall area under the curve (PR-AUC) and false-positive rate.

PaySim is a simulated dataset. The results apply only to this simulation and do not show how the models would perform on a real banking service.

## Data

The dataset is **not** included in this repository because the file is about 493 MB. It is the public PaySim dataset from Kaggle, downloaded on 29 November 2026:

- Source: https://www.kaggle.com/datasets/mtalaltariq/paysim-data/data
- Original file name on Kaggle: `PS_20174392719_1491204439457_log.csv`

Check values for the downloaded file:

| Check | Expected value |
|---|---|
| Rows | 6,362,620 |
| Fraudulent transactions | 8,213 (0.1291%) |
| Fraud in TRANSFER / CASH_OUT | 4,097 / 4,116 |
| Fraud in other transaction types | 0 |
| Missing values in the columns used | 0 |

The script prints these values when it runs, so they can be compared.

## Method in brief

- **Predictors:** transaction type and amount only. The balance columns, account names and the `isFlaggedFraud` field are not used, because the PaySim documentation warns against the balance columns and the other fields identify accounts or reveal the answer.
- **Split:** the earliest 80% of time steps are used for training and the remaining steps for testing (split after step 355).
- **Preprocessing:** transaction type is one-hot encoded. For Logistic Regression the amount is log-transformed and scaled, with the scaler fitted on the training data only. Random Forest uses the amount without scaling.
- **Models:** Logistic Regression and Random Forest, both with balanced class weights. No settings were tuned and no oversampling was used.
- **Evaluation:** precision, recall, F1 score, false-positive rate and accuracy at a threshold of 0.5, plus PR-AUC (average precision), which does not depend on a threshold.

## How to run

1. Download the dataset from Kaggle (link above) and put the CSV in the same folder as `paysim_experiment.py`.
2. Install the libraries: `pip install pandas scikit-learn matplotlib` (on Windows, if `pip` is not recognized, use `py -m pip install pandas scikit-learn matplotlib`).
3. Run the script, giving the CSV file name. If the name contains a space, put it in quotes:

   `python paysim_experiment.py PS_20174392719_1491204439457_log.csv`

   (on Windows, `py` can be used instead of `python`).

Random Forest training takes a few minutes on a laptop. The script prints the dataset check values, the split, the results table and the software versions, and it saves `results.csv` and `precision_recall_curves.png` in the same folder.

## Settings used for the reported results

| Setting | Value |
|---|---|
| Python | 3.14.5 |
| pandas / NumPy / scikit-learn | 3.1.1 / 2.5.5 / 1.9.1 |
| Random seed | 42 |
| Train / test split | Steps 1 to 355 / steps 356 to 743 |
| Classification threshold | 0.5 |
| Random Forest | 100 trees, minimum 10 samples per leaf, balanced class weights |
| Logistic Regression | Balanced class weights, maximum 1,000 iterations |

## Results

Test period: 1,248,736 transactions, of which 4,250 are fraudulent (0.340%). Threshold 0.5.

| Measure | Logistic Regression | Random Forest |
|---|---|---|
| Precision | 0.009 | 0.067 |
| Recall | 0.929 | 0.292 |
| F1 score | 0.018 | 0.109 |
| PR-AUC | 0.039 | 0.133 |
| False-positive rate | 0.353 | 0.014 |
| Accuracy | 0.649 | 0.984 |

A model that always predicts "legitimate" would score 99.66% accuracy on this test period and catch no fraud. The full numbers, including the confusion matrix counts, are in `results.csv`, and the precision-recall curves are in `precision_recall_curves.png`.

## Files

| File | Description |
|---|---|
| `paysim_experiment.py` | The full experiment: loading, split, preprocessing, training and evaluation |
| `results.csv` | Results table produced by the script |
| `precision_recall_curves.png` | Precision-recall curves on the test period |

## Limitations

- PaySim is simulated, so the results do not describe real customers or a live banking service.
- The results come from one run, one time-based split and one classification threshold.
- Only two models were compared, and no settings were tuned.
- A random split was not tested.

## Use of generative AI

ChatGPT and Claude were used to help plan the study, write the Python script, and draft and revise the paper. The script was run by the author on their own computer, and the results above come from that run.
