"""Random Forest training script
Usage: python rf_train.py --data-dir ../data/processed --models-dir ../models --results-dir ../results
"""
import argparse
import logging
from pathlib import Path

from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import GridSearchCV

from data_loader import load_processed_data
from train_utils import evaluate_and_save


def main():
    parser = argparse.ArgumentParser(description='Train Random Forest on processed data')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--no-grid', action='store_true', help='Skip hyperparameter search')
    parser.add_argument('--n-jobs', type=int, default=-1)
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('rf_train')

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    if args.no_grid:
        logger.info('Training RandomForest with default params')
        model = RandomForestClassifier(n_estimators=200, random_state=42, n_jobs=args.n_jobs)
        model.fit(X_train, y_train)
    else:
        logger.info('Running GridSearchCV for RandomForest (this may take time)')
        param_grid = {
            'n_estimators': [100, 200],
            'max_depth': [10, 20, None]
        }
        rf = RandomForestClassifier(random_state=42)
        gs = GridSearchCV(rf, param_grid, cv=3, scoring='f1', n_jobs=args.n_jobs, verbose=1)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        logger.info(f'Best RF params: {gs.best_params_}')

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'Random Forest')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
