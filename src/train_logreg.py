import joblib
from pathlib import Path
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import Pipeline
from sklearn.model_selection import train_test_split
from .utils_io import load_modeling_data
from .preprocess import get_preprocessor
from .metrics import evaluate_binary, save_metrics
from .config import MODELS_DIR, REPORTS_DIR

def train_logreg():
    df = load_modeling_data()
    y = df['default_flag']
    X = df.drop(columns=['default_flag'])

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.3, stratify=y, random_state=42
    )

    preprocessor, num_cols, cat_cols = get_preprocessor(X)
    logreg = LogisticRegression(max_iter=1000, class_weight='balanced')
    pipe = Pipeline(steps=[('prep', preprocessor), ('model', logreg)])

    pipe.fit(X_train, y_train)

    y_proba = pipe.predict_proba(X_test)[:, 1]
    y_pred = pipe.predict(X_test)

    metrics = evaluate_binary(y_test, y_proba, y_pred)
    save_metrics(metrics, REPORTS_DIR / "model_metrics.json")

    joblib.dump(pipe, MODELS_DIR / "logreg.pkl")

    return metrics

if __name__ == "__main__":
    results = train_logreg()
    print("ROC-AUC:", results["roc_auc"])