# Assignment 4 – Breast Cancer Classification using K-Nearest Neighbors (KNN)

## Objective
To develop a K-Nearest Neighbors (KNN) classification model that predicts
whether a breast tumor is **Malignant (M)** or **Benign (B)** based on
diagnostic measurements, helping a healthcare organization support early
and accurate cancer diagnosis.

## Dataset
**Breast Cancer Wisconsin Diagnostic Dataset**
Kaggle link: https://www.kaggle.com/datasets/uciml/breast-cancer-wisconsin-data

The notebook/script loads the dataset directly from the Kaggle CSV file
(`data.csv`, 569 rows × 33 columns) using `pd.read_csv("data.csv")`. To
run this project yourself:
1. Download `data.csv` from the Kaggle link above.
2. Place it in the same folder as `Assignment-4.py` / `Assignment-4.ipynb`.
3. Run the script/notebook.

Per the assignment instructions, the dataset file itself is **not**
uploaded to this repository — only the Kaggle link above is provided.

## Libraries Used
- `pandas` – data loading and manipulation
- `numpy` – numerical operations
- `matplotlib` / `seaborn` – data visualization
- `scikit-learn` – preprocessing (StandardScaler, LabelEncoder), train/test
  split, KNN model, and evaluation metrics

## Methodology
1. **Data Understanding** – Loaded the dataset, inspected the first five
   records, identified the 30 numerical diagnostic features and the
   `diagnosis` target variable, and reviewed dataset info/summary
   statistics.
2. **Data Preprocessing** –
   - Checked for missing values (none found).
   - Removed unnecessary columns (e.g. `id`, if present).
   - Encoded the target variable (`B` → 0, `M` → 1) using `LabelEncoder`.
   - Standardized all feature values using `StandardScaler` (fit on
     training data only, to avoid data leakage).
   - Split the data into 80% training / 20% testing sets.
3. **Model Development** – Trained a `KNeighborsClassifier` with `K = 5`
   and generated predictions on the test set.
4. **Model Evaluation** – Evaluated the model using Accuracy, Precision,
   Recall, and F1-Score, and visualized performance with a Confusion
   Matrix. Also included an optional K-value sweep (K = 1 to 20) to
   visualize how accuracy changes with K.
5. **Conclusion** – Summarized key findings, the importance of feature
   scaling in KNN, and a key limitation of the algorithm.

## Results
On the 20% held-out test set (114 samples), the KNN model (K = 5) achieved:

| Metric    | Score  |
|-----------|--------|
| Accuracy  | 0.9561 |
| Precision | 0.9744 |
| Recall    | 0.9048 |
| F1-Score  | 0.9383 |

**Confusion Matrix:**

|                  | Predicted Benign | Predicted Malignant |
|------------------|:---:|:---:|
| **Actual Benign**    | 71 | 1  |
| **Actual Malignant** | 4  | 38 |

**Observations:**
- The model achieves high overall accuracy, showing that the diagnostic
  measurements are strongly predictive of tumor malignancy once features
  are standardized.
- Recall on the Malignant class is the most clinically important metric,
  since a false negative (missing a malignant tumor) is far more
  dangerous than a false positive in a healthcare setting.
- Precision, recall, and F1-score are all close to accuracy, indicating
  the model is not heavily biased toward either class despite a mild
  class imbalance (357 Benign vs. 212 Malignant).
- A sweep of K from 1–20 shows accuracy is fairly stable around K = 5,
  supporting it as a reasonable choice of hyperparameter.

## Conclusion
This project applied a K-Nearest Neighbors classifier to the Breast
Cancer Wisconsin Diagnostic Dataset to distinguish malignant from benign
tumors using cell nuclei measurements. After cleaning the data, encoding
the diagnosis label, and standardizing all features, the KNN model
(K = 5) achieved strong accuracy, precision, recall, and F1-scores on the
held-out test set, with the confusion matrix showing very few
misclassifications. Feature scaling proved essential for KNN, since the
algorithm classifies points based on Euclidean distance; without
standardization, features measured on larger numeric scales (e.g. area)
would dominate the distance calculation and drown out equally important
features measured on smaller scales (e.g. smoothness), biasing
predictions. A key limitation of KNN is that it is computationally
expensive at prediction time, since it must calculate the distance from
a new point to every point in the training set, making it slow and
memory-intensive to scale to very large datasets compared to
model-based algorithms.

## How to Run
```bash
pip install pandas numpy matplotlib seaborn scikit-learn
python Assignment-4.py
# or, to run the notebook version:
jupyter notebook Assignment-4.ipynb
```
