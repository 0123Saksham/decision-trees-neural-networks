# Decision Trees & Neural Networks

COL774 Assignment 3 — Implementation of decision trees (with pruning and random forests) and neural networks (from-scratch backpropagation with transfer learning) for classification tasks.

**Student:** Saksham Kumar (2022CS51141)  
**Course:** COL774 — Machine Learning, IIT Delhi

## Project Structure

All submission files are organized under `2022CS51141/` as required by the assignment:

```
2022CS51141/
├── decision_tree.py          # From-scratch Decision Tree class and helpers
├── report.pdf                # Write-up with results, plots, and analysis
├── question_a/               # Part A: Decision tree construction (entropy)
│   └── a.py
├── question_b/               # Part B: One-hot encoded decision trees
│   └── b.py
├── question_c/               # Part C: Post-pruning (entropy)
│   └── c.py
├── question_d/               # Part D: Post-pruning (Gini impurity)
│   └── d.py
├── question_e/               # Part E: scikit-learn DecisionTreeClassifier
│   └── e.py
├── question_f/               # Part F: Random Forest (grid search)
│   └── f.py
└── neural_network/
    ├── neural_network.py     # From-scratch Neural Network with backpropagation
    ├── b.py                  # Part B: Hidden unit capacity sweep
    ├── c.py                  # Part C: Network depth sweep (sigmoid)
    ├── d.py                  # Part D: Depth sweep with ReLU activation
    ├── e.py                  # Part E: scikit-learn MLPClassifier
    ├── f.py                  # Part F: Transfer learning on digits
    └── outputs/              # Experiment outputs and test predictions
```

## Part 1: Decision Trees

Cricket match outcome prediction using a processed StatsGuru dataset. Covers:

- Entropy-based tree construction with median splits for continuous features
- One-hot encoding for multi-category attributes
- Greedy post-pruning on a validation set
- Gini impurity criterion comparison
- scikit-learn baseline with max-depth and CCP-alpha tuning
- Random Forest with grid search over `n_estimators`, `max_features`, and `min_samples_split`

### Running Decision Tree Experiments

```bash
cd 2022CS51141/question_a
python a.py <train_data_path> <val_data_path> <test_data_path> <output_folder_path>
```

Replace `question_a` and `a.py` with the appropriate part (`b`–`f`).

Each script writes a `result.csv` with a single `result` column containing test predictions.

## Part 2: Neural Networks

Devanagari character classification (36 consonant classes) and digit recognition (10 classes) on 32×32 grayscale images. Covers:

- Generic MLP with softmax output and cross-entropy loss, trained via mini-batch SGD
- Hidden unit and depth sweeps
- ReLU vs sigmoid activation comparison
- scikit-learn MLPClassifier baseline
- Transfer learning from consonants to digits

### Running Neural Network Experiments

```bash
cd 2022CS51141/neural_network
python b.py <train_data_path> <test_data_path> <output_folder_path>
```

Replace `b.py` with `c.py`, `d.py`, `e.py`, or `f.py` as needed.

Each script saves test predictions as `prediction_<part>.csv` with a `prediction` column.

## Requirements

- Python 3.8+
- numpy
- pandas
- matplotlib
- scikit-learn
- opencv-python (`cv2`)

Install dependencies:

```bash
pip install numpy pandas matplotlib scikit-learn opencv-python
```

## Datasets

Datasets are **not** included in this repository per assignment guidelines. Download them from the course resources:

- **Decision Trees:** `train.csv`, `validation.csv`, `test.csv` (cricket match data)
- **Neural Networks:** Devanagari consonant and digit image folders

## Report

See [`2022CS51141/report.pdf`](2022CS51141/report.pdf) for detailed results, plots, and observations across all parts.

## Course

COL774: Machine Learning — IIT Delhi
