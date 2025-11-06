"""Isolation Forest training script (unsupervised anomaly detection mapped to labels)
Usage: python iforest_train.py --data-dir ../data/processed --models-dir ../models --results-dir ../results

This script fits an IsolationForest on the training data and maps its anomaly
predictions to the project's label space (0=normal, 1=anomaly). The wrapper
exposes a predict method so the existing evaluation utilities can be reused.
"""
import argparse
import logging
from pathlib import Path

import numpy as np
from sklearn.ensemble import IsolationForest

from data_loader import load_processed_data
from train_utils import evaluate_and_save


class IsolationForestWrapper:
    """Wraps sklearn IsolationForest and exposes a predict(X) method returning 0/1 labels.

    sklearn's IsolationForest.predict returns 1 for inliers and -1 for outliers.
    We map that to 0 (normal) and 1 (anomaly) to match dataset labeling conventions.
    """
    def __init__(self, iso):
        self.iso = iso

    def predict(self, X):
        raw = self.iso.predict(X)
        # map: 1 -> 0 (normal), -1 -> 1 (anomaly)
        mapped = np.where(raw == 1, 0, 1)
        return mapped


def main():
    parser = argparse.ArgumentParser(description='Train IsolationForest (anomaly detection)')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--contamination', type=float, default=0.01, help='Contamination proportion for IsolationForest')
    parser.add_argument('--no-grid', action='store_true', help='Skip simple contamination search')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('iforest_train')

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    if args.no_grid:
        logger.info('Training IsolationForest with contamination=%s', args.contamination)
        iso = IsolationForest(random_state=42, contamination=args.contamination)
        iso.fit(X_train)
        model = IsolationForestWrapper(iso)
    else:
        logger.info('Searching contamination values to maximize training weighted-F1 (try a few values)')
        best_score = -1.0
        best = None
        for c in [0.001, 0.005, 0.01, 0.02, 0.05]:
            logger.info('Fitting IsolationForest contamination=%s', c)
            iso = IsolationForest(random_state=42, contamination=c)
            iso.fit(X_train)
            preds = np.where(iso.predict(X_train) == 1, 0, 1)
            # safe metric computation
            try:
                from sklearn.metrics import f1_score

                score = f1_score(y_train, preds, average='weighted')
            except Exception:
                score = 0.0
            logger.info('contamination=%s train weighted-F1=%.4f', c, score)
            if score > best_score:
                best_score = score
                best = iso

        model = IsolationForestWrapper(best)

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'IsolationForest')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
