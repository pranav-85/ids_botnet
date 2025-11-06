"""XGBoost training script
Supports GPU via --use-gpu flag when XGBoost built with GPU support.
"""
import argparse
import logging
from pathlib import Path

try:
    import xgboost as xgb
    XGB_AVAILABLE = True
except Exception:
    XGB_AVAILABLE = False

from data_loader import load_processed_data
from train_utils import evaluate_and_save


def main():
    parser = argparse.ArgumentParser(description='Train XGBoost on processed data')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--use-gpu', action='store_true', help='Attempt to use GPU for XGBoost')
    args = parser.parse_args()

    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('xgb_train')

    if not XGB_AVAILABLE:
        logger.error('xgboost is not installed. Install with: pip install xgboost')
        return

    logger.info('Loading data...')
    data = load_processed_data(args.data_dir)
    X_train, X_test = data['X_train'], data['X_test']
    y_train, y_test = data['y_train'], data['y_test']

    params = {
        'n_estimators': 200,
        'max_depth': 6,
        'learning_rate': 0.1,
        'use_label_encoder': False,
        'verbosity': 0,
        'eval_metric': 'logloss'
    }

    if args.use_gpu:
        # If GPU available in xgboost, use gpu_hist
        params['tree_method'] = 'gpu_hist'

    logger.info(f"Training XGBoost (use_gpu={args.use_gpu})")
    model = xgb.XGBClassifier(**params)
    model.fit(X_train, y_train)

    logger.info('Evaluating and saving model...')
    results = evaluate_and_save(model, X_test, y_test, args.results_dir, args.models_dir, 'XGBoost')
    logger.info(f"Saved model to {results['model_path']}")
    logger.info('Done')


if __name__ == '__main__':
    main()
