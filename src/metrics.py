from sklearn.metrics import roc_auc_score, classification_report, confusion_matrix
import json

def evaluate_binary(y_true, y_proba, y_pred):
    metrics = {
        "roc_auc": float(roc_auc_score(y_true, y_proba)),
        "classification_report": classification_report(y_true, y_pred, output_dict=True),
        "confusion_matrix": confusion_matrix(y_true, y_pred).tolist()
    }
    return metrics
def save_metrics(metrics, path):
    with open(path, 'w') as f:
        json.dump(metrics, f, indent=2)