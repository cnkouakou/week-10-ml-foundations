# Week 10: Machine Learning Foundations — Exercises

Welcome to your first machine learning week. You will train real models with scikit-learn, evaluate them honestly, and compare them side by side.

**Starter file:** `models.py` — five helper functions with docstrings. Your job is to fill in each function body so the tests pass, then use the helpers in the notebook tasks below.

**How to run the tests**

```bash
pip install -r requirements.txt
pytest -q
```

Run them often. A test that fails tells you exactly which function to look at.

---

## Part A — Complete the helpers in `models.py`

1. **`split_data(X, y, test_size=0.2, random_state=42)`** — split data into train and test sets and return `X_train, X_test, y_train, y_test`.
2. **`evaluate_regression(model, X_train, y_train, X_test, y_test)`** — fit the model on the training data, predict on the test data, and return a dict with keys `mae`, `rmse`, `r2`.
3. **`evaluate_classification(model, X_train, y_train, X_test, y_test)`** — same idea for classification. Return a dict with keys `accuracy`, `precision`, `recall`, `f1` (binary averaging, `zero_division=0`).
4. **`compare_models(models, X, y, cv=5)`** — given a dict of `name -> model`, return a dict of `name -> mean cross-validation score` (accuracy).
5. **`cluster_customers(X, n_clusters=3, random_state=42)`** — run KMeans and return `(labels, centers)`.

## Part B — Notebook tasks

Create a notebook `week10_models.ipynb` and work through these four tasks. Use your helpers from Part A wherever they fit.

1. **Predict house prices with linear regression.** Load a regression dataset (California Housing from scikit-learn, or another dataset your instructor provides). Split the data, train a `LinearRegression`, and report MAE, RMSE, and R². In one or two sentences: is the model good? What does R² tell you here?
2. **Classify Titanic survival.** Using the Titanic dataset (from seaborn or a CSV provided in class), train both a logistic regression and a decision tree on the same train/test split. Compare accuracy, precision, recall, and F1. Which model would you pick, and why?
3. **Compare models with cross-validation.** Pick one classification dataset and at least three models (for example: logistic regression, decision tree, random forest). Use `compare_models` to rank them by mean cross-validation accuracy. Note the winner — and whether the ranking matches your single-split result from Task 2.
4. **Segment customers with k-means.** Using the customer-style data provided in class (or a scaled numeric dataset of your choice), run `cluster_customers` with 3 clusters. Describe each cluster in plain words (for example, "high spend, low visits") based on the cluster centers.

## Deliverable

A notebook comparing **at least 3 models**, with a short written conclusion at the end: which model performed best, which metric you trusted most, and one thing you would try next to improve it.

## Submitting

1. Push your completed repo to GitHub — the Actions workflow runs the tests on every push.
2. Paste the link to your repository as your submission in Google Classroom.
