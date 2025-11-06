"""SVM training script
Trains a Support Vector Machine classifier and saves results.
"""
import argparse
import logging

from sklearn.svm import SVC
from sklearn.model_selection import GridSearchCV

from data_loader import load_processed_data
from train_utils import evaluate_and_save


def main():
    parser = argparse.ArgumentParser(description='Train SVM on processed data')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--use-grid', action='store_true', help='Run grid search')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('svm_train')

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    if args.use_grid:
        logger.info('Running GridSearchCV for SVM (may be slow)')
        param_grid = {
            'C': [0.1, 1, 10],
            'kernel': ['rbf'],
            'gamma': ['scale', 'auto']
        }
        svc = SVC(probability=True)
        gs = GridSearchCV(svc, param_grid, cv=3, scoring='f1', n_jobs=-1, verbose=1)
        gs.fit(X_train, y_train)
        model = gs.best_estimator_
        logger.info(f'Best SVM params: {gs.best_params_}')
    else:
        logger.info('Training SVM with default params')
        model = SVC(C=1.0, kernel='rbf', probability=True)
        model.fit(X_train, y_train)

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'SVM')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
