"""LightGBM training script
Supports GPU via --use-gpu flag when LightGBM built with GPU support.
"""
import argparse
import logging
from pathlib import Path

try:
    import lightgbm as lgb
    LGB_AVAILABLE = True
except Exception:
    LGB_AVAILABLE = False

from data_loader import load_processed_data
from train_utils import evaluate_and_save


def main():
    parser = argparse.ArgumentParser(description='Train LightGBM on processed data')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--use-gpu', action='store_true', help='Attempt to use GPU for LightGBM')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('lgb_train')

    if not LGB_AVAILABLE:
        logger.error('lightgbm is not installed. Install with: pip install lightgbm')
        return

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    params = {
        'n_estimators': 200,
        'max_depth': -1,
        'learning_rate': 0.1,
        'verbosity': -1
    }

    if args.use_gpu:
        params['device'] = 'gpu'

    logger.info(f"Training LightGBM (use_gpu={args.use_gpu})")
    model = lgb.LGBMClassifier(**params)
    model.fit(X_train, y_train)

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'LightGBM')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
