# Student Performance Prediction
A machine learning project that predicts whether a student will pass or fail based on personal and educational background factors, using the Students Performance dataset and three classification algorithms: Logistic Regression, Random Forest, and Gradient Boosting.

---

## Overview

This is a supervised classification problem. Since the original dataset had no pass/fail label, a target variable was created from the average of three exam scores (math, reading, writing). Students with an average score of 50 or higher were labeled **pass**; below 50, **fail**.

The goal isn't just high accuracy — it's to evaluate whether the models are actually useful for identifying students who may need academic support, which means paying close attention to performance on the minority ("fail") class, not just overall accuracy.

---

## Dataset

- **Source:** Students Performance dataset (Kaggle)
- **Size:** 1,000 rows, 8 columns, no missing values

| Column | Description |
|---|---|
| gender | Student gender |
| race/ethnicity | Student group category |
| parental level of education | Education level of the student's parent |
| lunch | Type of lunch received by the student |
| test preparation course | Whether the student completed the test preparation course |
| math score | Student score in math |
| reading score | Student score in reading |
| writing score | Student score in writing |

**Score summary:** average math score ≈ 66.09, average reading score ≈ 69.17, average writing score ≈ 68.05 — students generally scored slightly higher in reading and writing than math.

### Target Creation

```
average_score = (math score + reading score + writing score) / 3
target = "pass" if average_score >= 50 else "fail"
```

The original score columns were dropped from the input features after the target was created (keeping them would make the prediction trivial and unrealistic). Final input features: `gender`, `race/ethnicity`, `parental level of education`, `lunch`, `test preparation course`.

---

## Tech Stack

- Python (Jupyter Notebook)
- Pandas, NumPy
- Matplotlib, Seaborn
- Scikit-learn

---

## Implementation

### 1. Load the Dataset

```python
url = "/content/StudentsPerformance.csv"
data = pd.read_csv(url)
```

### 2. Exploratory Data Analysis

```python
print(data.head())
print(data.info())
print(data.describe())
```

A pairplot was used to visualize relationships between math, reading, and writing scores — all three subjects showed a strong positive correlation, with the strongest relationship between reading and writing.

### 3. Target Creation and Feature Selection

```python
# Create Target Column (Pass/Fail based on average score)
data['average_score'] = (data['math score'] + data['reading score'] + data['writing score']) / 3
data['target'] = data['average_score'].apply(lambda x: 'pass' if x >= 50 else 'fail')

# Feature Selection
X = data.drop(['math score', 'reading score', 'writing score', 'average_score', 'target'], axis=1)
y = data['target']

# Encode Categorical Variables
X = pd.get_dummies(X, drop_first=True)
```

### 4. Train-Test Split

```python
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)
```

### 5. Feature Scaling

```python
scaler = StandardScaler()
X_train = scaler.fit_transform(X_train)
X_test = scaler.transform(X_test)
```

> The scaler is fit only on the training set, then applied to both sets — this avoids data leakage into the test set.

### 6. Hyperparameter Tuning (Logistic Regression)

```python
param_grid = {
    "C": [0.01, 0.1, 1, 10, 100],
    "penalty": ["l2"],
    "solver": ["liblinear"]
}

grid_search = GridSearchCV(LogisticRegression(), param_grid, cv=5, scoring='accuracy')
grid_search.fit(X_train, y_train)

print("Best Parameters:", grid_search.best_params_)
print("Best Cross-Validation Accuracy:", grid_search.best_score_)

best_lr = LogisticRegression(C=grid_search.best_params_['C'], solver='liblinear')
best_lr.fit(X_train, y_train)

y_pred_best_lr = best_lr.predict(X_test)
print("Tuned Logistic Regression Accuracy:", accuracy_score(y_test, y_pred_best_lr))
print(classification_report(y_test, y_pred_best_lr))
```

---

## Models

| Model | Description |
|---|---|
| **Logistic Regression** | Baseline classifier. Learns the relationship between input features and the probability of passing. Simple and interpretable, but struggled to detect the "fail" class. |
| **Random Forest Classifier** | Builds multiple decision trees and combines their predictions via majority vote. Captures more complex feature relationships than Logistic Regression. |
| **Gradient Boosting Classifier** | Builds decision trees sequentially, with each tree correcting the errors of the previous ones. |

---

## Results

### Final Model Evaluation

| Model | Accuracy | Fail Precision | Fail Recall | Fail F1 | Pass Precision | Pass Recall | Pass F1 |
|---|---|---|---|---|---|---|---|
| Logistic Regression | 0.860 | 0.00 | 0.00 | 0.00 | 0.86 | 0.99 | 0.92 |
| Random Forest | 0.860 | 0.40 | 0.07 | 0.12 | 0.87 | 0.98 | 0.92 |
| Gradient Boosting | 0.855 | 0.00 | 0.00 | 0.00 | 0.86 | 0.99 | 0.92 |

### Hyperparameter Tuning (Logistic Regression)

| Best Parameter | Value |
|---|---|
| C | 10 |
| penalty | l2 |
| solver | liblinear |
| Best Cross-Validation Accuracy | 0.9075 |

---

## Analysis

All three models achieved similar accuracy (~85–86%), but this was misleading: the dataset is imbalanced, with far more "pass" than "fail" students. Each model learned that predicting "pass" almost every time was enough to keep accuracy high, while badly under-detecting the minority "fail" class.

- **Logistic Regression** and **Gradient Boosting** failed to identify any failing students (fail recall = 0.00).
- **Random Forest** performed best on the minority class, but still only caught a small fraction of failing students (fail recall = 0.07).
- Hyperparameter tuning improved cross-validation accuracy to 0.9075, but did not fix the underlying class-imbalance problem.
- Confusion matrices confirmed that all models were biased toward predicting the majority ("pass") class.

**Key takeaway:** Accuracy alone is not a reliable metric on imbalanced datasets. A model can look strong on accuracy while completely failing at its actual purpose — identifying at-risk students.

---

## Figures

`![Loading the dataset](docs/images/fig1-load-dataset.png)`
`![First rows of the dataset](docs/images/fig2-first-rows.png)`
`![Dataset information and structure](docs/images/fig3-dataset-info.png)`
`![Statistical summary of student scores](docs/images/fig4-stat-summary.png)`
`![Creating the average score and target column](docs/images/fig5-target-creation.png)`
`![Pairplot of math, reading, writing scores](docs/images/fig6-pairplot.png)`
`![One-hot encoding categorical variables](docs/images/fig7-one-hot-encoding.png)`
`![Train-test split code](docs/images/fig8-train-test-split.png)`
`![Feature scaling using StandardScaler](docs/images/fig9-feature-scaling.png)`
`![Logistic Regression evaluation output](docs/images/fig10-logreg-eval.png)`
`![Random Forest evaluation output](docs/images/fig11-rf-eval.png)`
`![Gradient Boosting evaluation output](docs/images/fig12-gb-eval.png)`
`![Model accuracy comparison chart](docs/images/fig13-accuracy-comparison.png)`
`![GridSearchCV hyperparameter tuning output](docs/images/fig14-gridsearch-output.png)`
`![Confusion matrix for Logistic Regression](docs/images/fig15-confusion-logreg.png)`
`![Confusion matrix for Random Forest](docs/images/fig16-confusion-rf.png)`
`![Confusion matrix for Gradient Boosting](docs/images/fig17-confusion-gb.png)`

> Add the notebook screenshots/plots to `docs/images/` using the filenames above (Figures 1–17, in the order they appear in the report). Once the files exist in the repo, the placeholders will render automatically on GitHub.

---

## Future Improvements

- Handle class imbalance using class weighting, oversampling, undersampling, or SMOTE
- Add more features: attendance, study hours, previous grades, participation
- Re-evaluate with a focus on minority-class metrics rather than overall accuracy

---

## References

1. Students Performance Dataset — Kaggle
2. Scikit-learn Documentation — Logistic Regression, Random Forest Classifier, Gradient Boosting Classifier, GridSearchCV, StandardScaler, evaluation metrics
3. Pandas Documentation — data loading, preprocessing, and manipulation
4. NumPy Documentation — numerical computing in Python
5. Matplotlib Documentation — data visualization in Python
6. Seaborn Documentation — statistical data visualization in Python
