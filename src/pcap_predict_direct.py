from __future__ import annotations

import argparse
import importlib.machinery
import importlib.util
import logging
import numbers
import sys
from pathlib import Path
from typing import Optional


def load_capture_module(module_path: Path):
    """Dynamically load capture_and_predict.py as a module and return it."""
    loader = importlib.machinery.SourceFileLoader('capture_and_predict_dynamic', str(module_path))
    spec = importlib.util.spec_from_loader(loader.name, loader)
    module = importlib.util.module_from_spec(spec)
    loader.exec_module(module)
    return module


def setup_logging(level: str = 'INFO') -> logging.Logger:
    logging.basicConfig(level=getattr(logging, level.upper()), format='%(asctime)s - %(levelname)s - %(message)s')
    logger = logging.getLogger('pcap_predict_direct')
    return logger


def main():
    parser = argparse.ArgumentParser(description='Direct PCAP -> Predictions using capture_and_predict pipeline')
    parser.add_argument('--pcap', required=True, help='Path to pcap file')
    parser.add_argument('--jar', required=True, help='Path to SimpleFlowMeter jar')
    parser.add_argument('--java-lib-path', required=True, help='Path to jnetpcap native library folder')
    parser.add_argument('--models-dir', required=True, help='Directory containing trained models and scaler/encoder')
    parser.add_argument('--flows-out', default='output', help='Directory to write flows and predictions')
    parser.add_argument('--model-type', default='rf', choices=['rf','xgb','lgb','svm','iforest','kmeans'], help='Model type to use')
    parser.add_argument('--log-level', default='INFO', help='Logging level')

    args = parser.parse_args()

    logger = setup_logging(args.log_level)

    pcap = Path(args.pcap).resolve()
    jar = Path(args.jar).resolve()
    java_lib = Path(args.java_lib_path).resolve()
    models_dir = Path(args.models_dir).resolve()
    flows_out = Path(args.flows_out).resolve()

    if not pcap.exists():
        logger.error('PCAP not found: %s', pcap)
        sys.exit(1)
    if not jar.exists():
        logger.error('Jar not found: %s', jar)
        sys.exit(1)
    if not java_lib.exists():
        logger.error('Java native lib path not found: %s', java_lib)
        sys.exit(1)
    if not models_dir.exists():
        logger.error('Models directory not found: %s', models_dir)
        sys.exit(1)

    # locate capture_and_predict.py next to this file
    this_dir = Path(__file__).resolve().parent
    capture_py = this_dir / 'capture_and_predict.py'
    if not capture_py.exists():
        logger.error('capture_and_predict.py not found next to this script: %s', capture_py)
        sys.exit(1)

    logger.info('Loading capture pipeline from %s', capture_py)
    try:
        cap_mod = load_capture_module(capture_py)
    except Exception as e:
        logger.exception('Failed to load capture_and_predict.py: %s', e)
        sys.exit(1)

    # Ensure the loaded module has the function we need
    if not hasattr(cap_mod, 'process_single_pcap'):
        logger.error('Loaded module has no process_single_pcap function')
        sys.exit(1)

    # Call process_single_pcap and print the resulting CSV path if any
    try:
        flows_out.mkdir(parents=True, exist_ok=True)
        result = cap_mod.process_single_pcap(
            capture_file=pcap,
            flows_out=flows_out,
            jar=jar,
            java_lib=java_lib,
            models_dir=models_dir,
            model_type=args.model_type
        )

        if result:
            logger.info('Predictions written to: %s', result)
            # Try to print a short summary of predictions
            try:
                import pandas as pd
                df = pd.read_csv(result)
                if 'prediction' in df.columns:
                    print('\nPrediction counts:')
                    print(df['prediction'].value_counts().to_string())

                    # Heuristic: mark rows likely to be attacks and save annotated CSV
                    def _is_attack_val(v) -> bool:
                        # numeric values: treat 1 or -1 as attack signals (common encodings)
                        try:
                            if isinstance(v, numbers.Number):
                                if v == 1 or v == -1:
                                    return True
                                return False
                        except Exception:
                            pass
                        # string values: look for keywords
                        s = str(v).lower()
                        keywords = ['bot', 'mal', 'attack', 'ddos', 'dos', 'worm', 'trojan', 'backdoor', 'malware']
                        return any(k in s for k in keywords)

                    df['is_attack'] = df['prediction'].apply(_is_attack_val)
                    attack_count = int(df['is_attack'].sum())
                    total = len(df)
                    logger.info('Detected %d potential attack flows out of %d (%.2f%%)', attack_count, total, (attack_count / total * 100) if total else 0.0)

                    # Save annotated CSV next to original predictions file
                    annotated_path = Path(result).with_name(Path(result).stem + '_annotated.csv')
                    try:
                        df.to_csv(annotated_path, index=False)
                        logger.info('Annotated predictions saved to: %s', annotated_path)
                    except Exception as e:
                        logger.warning('Failed to write annotated CSV: %s', e)
                else:
                    print('\nNo `prediction` column found in output CSV')
            except Exception as e:
                logger.warning('Could not read output CSV for summary: %s', e)
        else:
            logger.error('process_single_pcap returned no result')

    except Exception as e:
        logger.exception('Error while processing pcap: %s', e)
        sys.exit(1)


if __name__ == '__main__':
    main()
