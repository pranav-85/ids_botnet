from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import logging
import sys
from pathlib import Path
from typing import Iterable, List


def load_capture_module(module_path: Path):
    loader = importlib.machinery.SourceFileLoader('capture_and_predict_dynamic', str(module_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def find_flow_files(flow_csv: Path = None, flow_dir: Path = None) -> List[Path]:
    files = []
    if flow_csv:
        p = Path(flow_csv)
        if p.exists():
            files.append(p)
    if flow_dir:
        d = Path(flow_dir)
        if d.exists():
            files.extend(sorted(d.glob('*_Flow.csv')))
            # also accept files that end with _Flow.csv or contain Flow
            files.extend(sorted(d.glob('*Flow*.csv')))
    # dedupe and return
    seen = set()
    out = []
    for f in files:
        if str(f) not in seen:
            out.append(f)
            seen.add(str(f))
    return out


def setup_logging(level: str = 'INFO') -> logging.Logger:
    logging.basicConfig(level=getattr(logging, level.upper()), format='%(asctime)s - %(levelname)s - %(message)s')
    return logging.getLogger('predict_from_features')


def main():
    parser = argparse.ArgumentParser(description='Preprocess flow CSV(s) and predict using trained models')
    parser.add_argument('--flow-csv', help='Single flow CSV file to process')
    parser.add_argument('--flow-dir', help='Directory containing flow CSV files (will match *_Flow.csv)')
    parser.add_argument('--models-dir', required=True, help='Directory containing scaler.pkl and model files')
    parser.add_argument('--model-type', default='rf', choices=['rf','xgb','lgb','svm','iforest','kmeans'], help='Model type to use')
    parser.add_argument('--out-dir', default='predictions', help='Directory to write prediction CSVs')
    parser.add_argument('--log-level', default='INFO', help='Logging level')

    args = parser.parse_args()

    logger = setup_logging(args.log_level)

    module_path = Path(__file__).resolve().parent / 'capture_and_predict.py'
    if not module_path.exists():
        logger.error('capture_and_predict.py not found at %s', module_path)
        sys.exit(1)

    cap_mod = load_capture_module(module_path)

    if not hasattr(cap_mod, 'preprocess_df') or not hasattr(cap_mod, 'predict_and_attach'):
        logger.error('capture_and_predict.py does not expose preprocess_df/predict_and_attach')
        sys.exit(1)

    flow_files = find_flow_files(flow_csv=Path(args.flow_csv) if args.flow_csv else None, flow_dir=Path(args.flow_dir) if args.flow_dir else None)
    if not flow_files:
        logger.error('No flow files found to process')
        sys.exit(1)

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)

    for f in flow_files:
        try:
            logger.info('Processing flow file: %s', f)
            import pandas as pd
            df = pd.read_csv(f)

            X, feature_names = cap_mod.preprocess_df(df, Path(args.models_dir))
            out_df = cap_mod.predict_and_attach(df, X, Path(args.models_dir), model_type=args.model_type)

            out_name = out_dir / f'predictions_{f.stem}_{args.model_type}.csv'
            out_df.to_csv(out_name, index=False)
            logger.info('Wrote predictions to %s', out_name)
        except Exception as e:
            logger.exception('Failed to process %s: %s', f, e)


if __name__ == '__main__':
    main()
