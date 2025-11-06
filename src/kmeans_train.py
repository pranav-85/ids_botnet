"""KMeans training script (unsupervised clustering mapped to labels)
Usage: python kmeans_train.py --data-dir ../data/processed --models-dir ../models --results-dir ../results

This script fits KMeans on the training data and maps cluster ids to class labels
using majority vote on the training set. It then evaluates the mapped predictions on
the test set using the existing evaluate_and_save utilities (so output format matches
other trainers).
"""
import argparse
import logging
from pathlib import Path

import numpy as np
from sklearn.cluster import KMeans
from sklearn.metrics import f1_score

from data_loader import load_processed_data
from train_utils import evaluate_and_save


class KMeansClassifier:
    """Small wrapper to present a classifier-like interface around KMeans.

    It holds a fitted KMeans instance and a cluster->label mapping.
    """
    def __init__(self, kmeans, mapping):
        self.kmeans = kmeans
        self.mapping = mapping

    def predict(self, X):
        clusters = self.kmeans.predict(X)
        return np.array([self.mapping.get(int(c), 0) for c in clusters])


def _map_clusters_to_labels(kmeans, X, y):
    """Create a mapping from cluster_id -> majority label in y for points in X."""
    clusters = kmeans.predict(X)
    mapping = {}
    for c in np.unique(clusters):
        mask = clusters == c
        if mask.sum() == 0:
            mapping[int(c)] = 0
            continue
        labels, counts = np.unique(y[mask], return_counts=True)
        mapping[int(c)] = int(labels[counts.argmax()])
    return mapping


def main():
    parser = argparse.ArgumentParser(description='Train KMeans (cluster -> label mapping)')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--no-grid', action='store_true', help='Skip simple search for n_clusters')
    parser.add_argument('--n-clusters', type=int, default=2, help='Number of clusters to use when --no-grid is set')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('kmeans_train')

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    if args.no_grid:
        logger.info('Training KMeans with n_clusters=%d', args.n_clusters)
        km = KMeans(n_clusters=args.n_clusters, random_state=42)
        km.fit(X_train)
        mapping = _map_clusters_to_labels(km, X_train, y_train)
        model = KMeansClassifier(km, mapping)
    else:
        logger.info('Searching best n_clusters by training-set F1 (try 2..6)')
        best_score = -1.0
        best = None
        for k in range(2, 7):
            logger.info('Fitting KMeans k=%d', k)
            km = KMeans(n_clusters=k, random_state=42)
            km.fit(X_train)
            mapping = _map_clusters_to_labels(km, X_train, y_train)
            preds = np.array([mapping[int(c)] for c in km.predict(X_train)])
            try:
                score = f1_score(y_train, preds, average='weighted')
            except Exception:
                score = 0.0
            logger.info('k=%d train weighted-F1=%.4f', k, score)
            if score > best_score:
                best_score = score
                best = (km, mapping)

        km, mapping = best
        model = KMeansClassifier(km, mapping)

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'KMeans')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
