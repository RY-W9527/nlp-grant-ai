import pandas as pd
import numpy as np

from sklearn.model_selection import StratifiedKFold, cross_validate
from sklearn.pipeline import Pipeline
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import make_scorer, f1_score


# 1. data loading
df = pd.read_csv("ic_features.csv")

print("Data shape:", df.shape)
print("Class distribution:")
print(df["funding_result"].value_counts())


# 2. data processing
y = df["funding_result"].astype(int)

X = df.drop(columns=["funding_result"])

# 删除非特征列
for col in ["doc_id", "source_file"]:
    if col in X.columns:
        X = X.drop(columns=[col])

print("Number of features:", X.shape[1])

numeric_cols = X.columns.tolist()

preprocess = ColumnTransformer(
    transformers=[
        ("num", Pipeline([
            ("imputer", SimpleImputer(strategy="constant", fill_value=0)),
            ("scaler", StandardScaler())
        ]), numeric_cols)
    ],
    remainder="drop"
)


# 3. Logistic Regression
clf = LogisticRegression(
    max_iter=5000,
    solver="liblinear"        
)

pipe = Pipeline([
    ("prep", preprocess),
    ("clf", clf)
])


# 4. KFold
cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

scoring = {
    "roc_auc": "roc_auc",
    "f1": make_scorer(f1_score),
    "precision": "precision",
    "recall": "recall",
    "accuracy": "accuracy"
}

results = cross_validate(
    pipe,
    X,
    y,
    cv=cv,
    scoring=scoring,
    return_train_score=False
)

print("\n===== 5-Fold CV Results =====")
for metric in scoring.keys():
    scores = results[f"test_{metric}"]
    print(f"{metric:10s}: {scores.mean():.4f} ± {scores.std():.4f}")


# 5. model training
pipe.fit(X, y)


# 6. feature coefficient
feature_names = numeric_cols
coefs = pipe.named_steps["clf"].coef_[0]

coef_df = pd.DataFrame({
    "feature": feature_names,
    "coefficient": coefs
}).sort_values(by="coefficient", key=abs, ascending=False)

print("\n===== Top Feature Coefficients =====")
print(coef_df.head(10))
