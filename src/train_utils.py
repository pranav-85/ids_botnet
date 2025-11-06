"""Utilities for training: evaluation, saving models and reports."""
import os
import json
import joblib
import numpy as np
from pathlib import Path
from sklearn.metrics import (
    accuracy_score, precision_score, recall_score, f1_score,
    classification_report, confusion_matrix, roc_auc_score
)


def evaluate_and_save(model, X_test, y_test, results_dir, models_dir, model_name):
    """Evaluate model, save classification report, confusion matrix and model file.

    Returns results dict.
    """
    results_dir = Path(results_dir)
    models_dir = Path(models_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    models_dir.mkdir(parents=True, exist_ok=True)

    y_pred = model.predict(X_test)
    y_proba = model.predict_proba(X_test)[:, 1] if hasattr(model, 'predict_proba') else None

    accuracy = float(accuracy_score(y_test, y_pred))
    precision = float(precision_score(y_test, y_pred, average='weighted'))
    recall = float(recall_score(y_test, y_pred, average='weighted'))
    f1 = float(f1_score(y_test, y_pred, average='weighted'))

    if y_proba is not None and len(np.unique(y_test)) == 2:
        try:
            roc_auc = float(roc_auc_score([1 if v else 0 for v in y_test], y_proba))
        except Exception:
            roc_auc = None
    else:
        roc_auc = None

    class_report = classification_report(y_test, y_pred)
    conf_matrix = confusion_matrix(y_test, y_pred).tolist()

    results = {
        'model_name': model_name,
        'accuracy': accuracy,
        'precision': precision,
        'recall': recall,
        'f1_score': f1,
        'roc_auc': roc_auc,
        'classification_report': class_report,
        'confusion_matrix': conf_matrix
    }

    # Save text report
    report_path = results_dir / f"{model_name.lower().replace(' ', '_')}_classification_report.txt"
    with open(report_path, 'w') as f:
        f.write(f"{model_name} Classification Report\n")
        f.write('=' * 60 + '\n\n')
        f.write(class_report)
        f.write('\n\n')
        f.write('Confusion Matrix:\n')
        f.write(str(conf_matrix) + '\n')

    # Save JSON summary
    json_path = results_dir / f"{model_name.lower().replace(' ', '_')}_results.json"
    with open(json_path, 'w') as f:
        json.dump(results, f, indent=2)

    # Save model
    model_path = models_dir / f"{model_name.lower().replace(' ', '_')}_model.pkl"
    joblib.dump(model, model_path)

    results['report_path'] = str(report_path)
    results['model_path'] = str(model_path)

    return results
