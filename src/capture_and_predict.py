from __future__ import annotations

import argparse
import json
import logging
import os
import subprocess
import sys
import time
import threading
from datetime import datetime
from pathlib import Path
from typing import Dict, List, Optional, Tuple, Union

import joblib
import numpy as np
import pandas as pd
import shutil


def setup_logging(log_level: str = "INFO") -> logging.Logger:
    """Setup enhanced logging for the CLI tool."""
    log_dir = Path("logs")
    log_dir.mkdir(exist_ok=True)
    
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    log_file = log_dir / f"botnet_detection_{timestamp}.log"
    
    logging.basicConfig(
        level=getattr(logging, log_level.upper()),
        format='%(asctime)s - %(levelname)s - %(message)s',
        handlers=[
            logging.FileHandler(log_file),
            logging.StreamHandler(sys.stdout)
        ]
    )
    
    logger = logging.getLogger(__name__)
    logger.info(f"Botnet Detection CLI Tool started - Log file: {log_file}")
    return logger


def capture_with_scapy(pcap_path: Path, timeout: int = 10, count: int = None, interface: str = None):
    """Enhanced packet capture using scapy with interface selection.

    Args:
        pcap_path: Path to save the pcap file
        timeout: Capture timeout in seconds
        count: Maximum number of packets to capture
        interface: Network interface to capture from (e.g., "Ethernet", "Wi-Fi")
    
    Requires scapy to be installed and elevated privileges.
    """
    try:
        from scapy.all import sniff, wrpcap, get_if_list
    except Exception:
        raise RuntimeError('scapy not available - install with: pip install scapy')

    # List available interfaces if none specified
    if interface is None:
        interfaces = get_if_list()
        print(f"Available interfaces: {interfaces}")
        if interfaces:
            interface = interfaces[0]  # Use first available interface
            print(f"Using default interface: {interface}")
    
    logger = logging.getLogger(__name__)
    logger.info(f'Capturing packets with scapy for {timeout}s (max {count} packets) on {interface} -> {pcap_path}')
    
    packets = sniff(timeout=timeout, count=count, iface=interface)
    wrpcap(str(pcap_path), packets)
    logger.info(f'Capture completed: {len(packets)} packets saved to {pcap_path}')


def capture_with_tshark(pcap_path: Path, duration: int = 10, interface: str = None):
    """Enhanced capture using tshark/dumpcap with interface selection for WSL.

    Args:
        pcap_path: Path to save the pcap file  
        duration: Capture duration in seconds
        interface: Network interface to capture from (e.g., eth0, wlan0)
    
    Uses dumpcap or tshark for packet capture on Linux.
    """
    # Try dumpcap first, then tshark, then tcpdump as fallback
    capture_tool = shutil.which('dumpcap') or shutil.which('tshark') or shutil.which('tcpdump')
    if not capture_tool:
        raise RuntimeError('No capture tool found - install wireshark-common or tcpdump: sudo apt install wireshark-common tcpdump')

    logger = logging.getLogger(__name__)
    
    if 'dumpcap' in capture_tool or 'tshark' in capture_tool:
        cmd = [capture_tool, '-w', str(pcap_path), '-a', f'duration:{duration}']
        if interface:
            cmd.extend(['-i', interface])
    else:  # tcpdump fallback
        cmd = ['sudo', 'tcpdump', '-w', str(pcap_path), '-G', str(duration), '-W', '1']
        if interface:
            cmd.extend(['-i', interface])
    
    logger.info(f'Running: {" ".join(cmd)}')
    
    proc = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if proc.returncode != 0:
        logger.error(f'Capture tool stderr: {proc.stderr}')
        if 'permission' in proc.stderr.lower():
            raise RuntimeError(f'Permission denied - try: sudo {" ".join(cmd[1:] if cmd[0] == "sudo" else cmd)}')
        raise RuntimeError(f'Capture failed with exit {proc.returncode}')
    
    logger.info(f'Capture completed successfully: {pcap_path}')


def run_simpleflowmeter(jar_path: Path, java_lib_path: Path, input_pcap: Path, out_dir: Path):
    """Run the Java jar to extract flows from input_pcap into out_dir for WSL/Linux.

    Uses Linux-compatible paths and library loading.
    """
    out_dir.mkdir(parents=True, exist_ok=True)

    logger = logging.getLogger(__name__)
    
    # For WSL/Linux, use the Linux jnetpcap libraries
    linux_lib_path = java_lib_path.parent / "linux" / "jnetpcap-1.4.r1425"
    if not linux_lib_path.exists():
        linux_lib_path = java_lib_path  # fallback to provided path
        
    # Build command with proper Linux library path
    lib_arg = f'-Djava.library.path={str(linux_lib_path)}'
    cmd = ['java', lib_arg, '-jar', str(jar_path), str(input_pcap), str(out_dir)]
    
    logger.info(f'Running: {" ".join(cmd)}')
    proc = subprocess.run(cmd, check=False, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)
    
    logger.info(f'CICFlowMeter output:\n{proc.stdout}')
    
    if proc.returncode != 0:
        logger.error(f'CICFlowMeter failed with exit code {proc.returncode}')
        logger.error(f'Output: {proc.stdout}')
        raise RuntimeError(f'Java flow extractor failed (exit {proc.returncode}). Check Java installation and jnetpcap libraries.')


def find_flow_csvs(out_dir: Path) -> List[Path]:
    files = list(out_dir.glob('*_Flow.csv'))
    # also include any file that ends with _Flow.csv
    return files


def read_and_concatenate_csvs(files: List[Path]) -> pd.DataFrame:
    dfs = []
    for f in files:
        try:
            df = pd.read_csv(f)
            dfs.append(df)
        except Exception as e:
            print(f'Failed to read {f}: {e}')
    if not dfs:
        raise RuntimeError('No flow CSV files could be read')
    return pd.concat(dfs, ignore_index=True)


def preprocess_df(df: pd.DataFrame, models_dir: Path) -> Tuple[np.ndarray, List[str]]:
    """Preprocess the DataFrame to a feature matrix expected by the saved scaler/model.

    Strategy:
    - Drop obviously non-numeric columns: `Flow ID`, `Src IP`, `Dst IP`, `Timestamp`, `Label` if present.
    - Convert protocol column `prot` to numeric (map TCP/UDP/Others -> integers).
    - Fill NaNs with 0.
    - If a scaler exists in models_dir (scaler.pkl), try to select the same feature order
      using scaler.feature_names_in_ if available. Otherwise, use the numeric columns order.
    """
    df = df.copy()
    # normalize common header names (FlowFeature names)
    drop_cols = []
    for col in ['Flow ID', 'fid', 'Src IP', 'src_ip', 'Dst IP', 'dst_ip', 'Timestamp', 'tstp', 'Label', 'LBL']:
        if col in df.columns:
            drop_cols.append(col)
    df = df.drop(columns=drop_cols, errors='ignore')

    # protocol column may be called 'prot' or 'Protocol'
    prot_candidates = [c for c in df.columns if c.lower() in ('prot', 'protocol')]
    if prot_candidates:
        prot_col = prot_candidates[0]
        def map_prot(v):
            if pd.isna(v):
                return 0
            try:
                # numeric
                n = int(float(v))
                if n == 6:
                    return 6
                if n == 17:
                    return 17
                return n
            except Exception:
                s = str(v).upper()
                if 'TCP' in s:
                    return 6
                if 'UDP' in s:
                    return 17
                return 0

        df[prot_col] = df[prot_col].apply(map_prot)

    # Select numeric columns only
    numeric_df = df.select_dtypes(include=[np.number])

    # Fill NaNs
    numeric_df = numeric_df.fillna(0)

    scaler_path = models_dir / 'scaler.pkl'
    features = list(numeric_df.columns)
    X = numeric_df.values

    if scaler_path.exists():
        scaler = joblib.load(scaler_path)
        # If scaler knows feature names, reorder/validate
        if hasattr(scaler, 'feature_names_in_'):
            feature_names = list(scaler.feature_names_in_)
            missing = [f for f in feature_names if f not in numeric_df.columns]
            if missing:
                # Instead of failing hard, create missing columns filled with zeros so we can proceed.
                # This is a best-effort compatibility fix: if the flow extractor omitted features,
                # adding zero-valued columns lets the scaler transform succeed and the model run,
                # though predictions may be affected by the missing info.
                logging.getLogger(__name__).warning(
                    'Scaler expects features %s but missing columns %s in extracted flows - filling missing cols with zeros',
                    feature_names,
                    missing,
                )
                for m in missing:
                    numeric_df[m] = 0
            # Now safe to select in scaler order
            X = numeric_df[feature_names].values
        else:
            # try to validate number of features
            if hasattr(scaler, 'n_features_in_'):
                if scaler.n_features_in_ != X.shape[1]:
                    raise RuntimeError(f'Scaler expects {scaler.n_features_in_} features but input has {X.shape[1]} columns')
        X = scaler.transform(X)
        features = list(numeric_df.columns) if not hasattr(scaler, 'feature_names_in_') else list(scaler.feature_names_in_)

        # If a PCA transformer was saved during training, apply it so the feature
        # dimensionality matches what the model expects. Many training pipelines
        # perform PCA after scaling (see notebooks), so we try to apply pca.pkl
        # when present in the models directory.
        pca_path = models_dir / 'pca.pkl'
        if pca_path.exists():
            try:
                pca = joblib.load(pca_path)
                X = pca.transform(X)
                # PCA components are unnamed; return synthesized feature names
                features = [f'PC{i+1}' for i in range(X.shape[1])]
                logging.getLogger(__name__).info('Applied PCA transform: reduced features to %d components', X.shape[1])
            except Exception as e:
                logging.getLogger(__name__).warning('Failed to apply PCA from %s: %s', pca_path, e)
    else:
        # No scaler found. Try to align features to the model if possible.
        print('No scaler.pkl found in models dir; attempting to align features to model if possible')
        model_path = models_dir / 'random_forest_model.pkl'
        if model_path.exists():
            try:
                model = joblib.load(model_path)
                # If model stores feature names (sklearn >=1.0 may have feature_names_in_)
                if hasattr(model, 'feature_names_in_'):
                    model_feats = list(model.feature_names_in_)
                    missing = [f for f in model_feats if f not in numeric_df.columns]
                    if missing:
                        raise RuntimeError(f'Model expects features {model_feats} but these are missing from extracted flows: {missing}')
                    X = numeric_df[model_feats].values
                    features = model_feats
                elif hasattr(model, 'n_features_in_'):
                    nreq = int(model.n_features_in_)
                    if numeric_df.shape[1] == nreq:
                        X = numeric_df.values
                        features = list(numeric_df.columns)
                    elif numeric_df.shape[1] > nreq:
                        # try to find matching columns by name heuristics
                        candidates = [c for c in numeric_df.columns if c.lower() in (str(c).lower() for c in numeric_df.columns)]
                        # fallback: take the first nreq numeric columns (warn)
                        print(f'Warning: model expects {nreq} features but extracted CSV has {numeric_df.shape[1]}. Selecting first {nreq} numeric columns as a fallback.')
                        X = numeric_df.iloc[:, :nreq].values
                        features = list(numeric_df.columns[:nreq])
                    else:
                        raise RuntimeError(f'Model expects {nreq} features but extracted CSV has only {numeric_df.shape[1]} numeric columns')
            except Exception as me:
                # Could not align to model automatically
                raise RuntimeError('No scaler found and failed to auto-align features to model: ' + str(me))
        else:
            print('No random_forest_model.pkl found in models dir; proceeding without scaling and without alignment')

    return X, features


def load_model_by_type(models_dir: Path, model_type: str = "rf"):
    """Load model by type with fallback options.
    
    Args:
        models_dir: Directory containing model files
        model_type: Model type - rf, xgb, lgb, svm, iforest, kmeans, cnn
        
    Returns:
        Loaded model object
    """
    model_files = {
        "rf": "random_forest_model.pkl",
        "xgb": "xgboost_model.pkl", 
        "lgb": "lightgbm_model.pkl",
        "svm": "svm_model.pkl",
        "iforest": "isolationforest_model.pkl",
        "kmeans": "kmeans_model.pkl",
        "cnn": "cnn_model.pth"
    }
    
    if model_type not in model_files:
        available = ", ".join(model_files.keys())
        raise ValueError(f"Unknown model type '{model_type}'. Available: {available}")
    
    model_path = models_dir / model_files[model_type]
    if not model_path.exists():
        # Try to find any available model as fallback
        for fallback_type, fallback_file in model_files.items():
            fallback_path = models_dir / fallback_file
            if fallback_path.exists():
                logging.getLogger(__name__).warning(
                    f"Model {model_type} not found, using {fallback_type} instead"
                )
                return joblib.load(fallback_path), fallback_type
        raise RuntimeError(f"No models found in {models_dir}")
    
    if model_type == "cnn":
        # Handle PyTorch models differently
        try:
            import torch
            model = torch.load(model_path, map_location='cpu')
            return model, model_type
        except ImportError:
            raise RuntimeError("PyTorch not available for CNN model")
    
    return joblib.load(model_path), model_type


def predict_and_attach(df: pd.DataFrame, X: np.ndarray, models_dir: Path, model_type: str = "rf") -> pd.DataFrame:
    """Enhanced prediction with multi-model support and detailed output.
    
    Args:
        df: Original dataframe with flow features
        X: Preprocessed feature matrix
        models_dir: Directory containing model files  
        model_type: Type of model to use for prediction
        
    Returns:
        DataFrame with original data plus predictions and confidence scores
    """
    logger = logging.getLogger(__name__)
    
    # Load the specified model
    model, actual_model_type = load_model_by_type(models_dir, model_type)
    logger.info(f"Using {actual_model_type} model for predictions")

    # Make predictions
    if hasattr(model, 'predict_proba'):
        y_proba = model.predict_proba(X)
    else:
        y_proba = None

    preds = model.predict(X)

    # Load label encoder if available
    le_path = models_dir / 'label_encoder.pkl'
    if le_path.exists():
        try:
            le = joblib.load(le_path)
            try:
                preds_readable = le.inverse_transform(preds)
            except Exception as e:
                logger.warning(f"Label encoder transform failed: {e}")
                preds_readable = preds
        except Exception as e:
            logger.warning(f"Failed to load label encoder: {e}")
            preds_readable = preds
    else:
        preds_readable = preds

    # Create output dataframe
    out = df.copy()
    out['prediction'] = preds_readable
    out['model_type'] = actual_model_type
    out['timestamp'] = datetime.now().isoformat()
    
    # Add probability scores if available
    if y_proba is not None:
        try:
            if y_proba.shape[1] == 2:
                out['confidence_benign'] = y_proba[:, 0]
                out['confidence_botnet'] = y_proba[:, 1] 
                out['max_confidence'] = np.max(y_proba, axis=1)
            else:
                # Multi-class case
                out['max_confidence'] = np.max(y_proba, axis=1)
        except Exception as e:
            logger.warning(f"Failed to add confidence scores: {e}")

    # Add alert level based on confidence
    if 'confidence_botnet' in out.columns:
        out['alert_level'] = out['confidence_botnet'].apply(
            lambda x: 'HIGH' if x > 0.8 else 'MEDIUM' if x > 0.6 else 'LOW'
        )
    
    # Log detection summary
    if 'prediction' in out.columns:
        detection_counts = out['prediction'].value_counts()
        logger.info(f"Detection summary: {detection_counts.to_dict()}")
        
        if 'confidence_botnet' in out.columns:
            high_confidence_threats = (out['confidence_botnet'] > 0.8).sum()
            if high_confidence_threats > 0:
                logger.warning(f"HIGH CONFIDENCE THREATS DETECTED: {high_confidence_threats} flows")

    return out


def process_batch_pcaps(pcap_dir: Path, **kwargs) -> List[Path]:
    """Process multiple pcap files in a directory.
    
    Args:
        pcap_dir: Directory containing pcap files
        **kwargs: Arguments to pass to main processing function
        
    Returns:
        List of output CSV files generated
    """
    logger = logging.getLogger(__name__)
    pcap_files = list(pcap_dir.glob("*.pcap")) + list(pcap_dir.glob("*.pcapng"))
    
    if not pcap_files:
        raise RuntimeError(f"No pcap files found in {pcap_dir}")
    
    logger.info(f"Found {len(pcap_files)} pcap files to process")
    output_files = []
    
    for pcap_file in pcap_files:
        try:
            logger.info(f"Processing {pcap_file.name}...")
            
            # Create output directory for this pcap
            output_dir = kwargs.get('flows_out', Path('output')) / pcap_file.stem
            output_dir.mkdir(parents=True, exist_ok=True)
            
            # Process single pcap
            kwargs_copy = kwargs.copy()
            kwargs_copy['capture_file'] = pcap_file
            kwargs_copy['flows_out'] = output_dir
            
            result_file = process_single_pcap(**kwargs_copy)
            if result_file:
                output_files.append(result_file)
                
        except Exception as e:
            logger.error(f"Failed to process {pcap_file}: {e}")
            continue
    
    return output_files


def monitor_realtime_capture(interface: str, duration: int, **kwargs) -> Optional[Path]:
    """Real-time monitoring mode for tcpreplay integration.
    
    Args:
        interface: Network interface to monitor
        duration: Monitoring duration in seconds
        **kwargs: Additional arguments for processing
        
    Returns:
        Path to output file with predictions
    """
    logger = logging.getLogger(__name__)
    logger.info(f"Starting real-time monitoring on {interface} for {duration} seconds")
    logger.info("This mode is ideal for tcpreplay attack simulation")
    logger.info("Start tcpreplay in another terminal to inject attack traffic")
    
    # Create timestamped capture file
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    capture_file = Path(f"capture_realtime_{timestamp}.pcap")
    
    try:
        # Start packet capture
        capture_with_scapy(capture_file, timeout=duration, interface=interface)
        
        if not capture_file.exists() or capture_file.stat().st_size == 0:
            logger.warning("No packets captured - check interface name and traffic")
            return None
            
        # Process the captured traffic
        kwargs_copy = kwargs.copy()
        kwargs_copy['capture_file'] = capture_file
        
        result_file = process_single_pcap(**kwargs_copy)
        
        # Cleanup temporary capture file
        if capture_file.exists():
            capture_file.unlink()
            
        return result_file
        
    except Exception as e:
        logger.error(f"Real-time monitoring failed: {e}")
        if capture_file.exists():
            capture_file.unlink()
        raise


def process_single_pcap(capture_file: Path, flows_out: Path, jar: Path, 
                       java_lib: Path, models_dir: Path, model_type: str = "rf") -> Optional[Path]:
    """Process a single pcap file through the complete pipeline.
    
    Returns:
        Path to the output predictions CSV file
    """
    logger = logging.getLogger(__name__)
    
    # Step 1: Run Java flow extractor
    run_simpleflowmeter(jar, java_lib, capture_file, flows_out)

    # Step 2: Load and concatenate CSVs
    files = find_flow_csvs(flows_out)
    logger.info(f'Found flow CSVs: {[f.name for f in files]}')
    
    if not files:
        logger.error('No flow CSV files were produced by the flow extractor')
        return None
        
    df = read_and_concatenate_csvs(files)
    logger.info(f'Loaded {len(df)} flow records')

    # Step 3: Preprocess features
    X, feature_names = preprocess_df(df, models_dir)
    logger.info(f'Preprocessed to {X.shape[1]} features: {X.shape[0]} samples')

    # Step 4: Predict and save results
    out_df = predict_and_attach(df, X, models_dir, model_type)
    
    # Generate output filename with timestamp and model type
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    out_filename = f'predictions_{model_type}_{timestamp}.csv'
    out_path = flows_out / out_filename
    
    out_df.to_csv(out_path, index=False)
    logger.info(f'Predictions saved to {out_path}')
    
    return out_path


def main():
    parser = argparse.ArgumentParser(
        description='Enhanced Botnet Detection CLI Tool - Capture, Extract Flows, and Predict',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  # Process existing pcap file
  python capture_and_predict.py --capture-file attack.pcap --jar flowmeter.jar --java-lib-path lib/

  # Real-time monitoring for tcpreplay
  python capture_and_predict.py --monitor --interface "Ethernet" --capture-duration 120 --jar flowmeter.jar --java-lib-path lib/

  # Batch process multiple pcap files  
  python capture_and_predict.py --batch-dir attack_samples/ --jar flowmeter.jar --java-lib-path lib/
        """
    )
    
    # Input options (mutually exclusive)
    input_group = parser.add_mutually_exclusive_group()
    input_group.add_argument('--capture-file', type=str, help='Path to pcap file to process')
    input_group.add_argument('--monitor', action='store_true', help='Real-time monitoring mode')
    input_group.add_argument('--batch-dir', type=str, help='Directory containing multiple pcap files')
    
    # Capture options
    parser.add_argument('--interface', type=str, help='Network interface for live capture (e.g., "Ethernet", "Wi-Fi")')
    parser.add_argument('--capture-duration', type=int, default=30, help='Seconds to capture (default: 30)')
    
    # Flow extraction options
    parser.add_argument('--jar', required=True, help='Path to CICFlowMeter SimpleFlowMeter jar file')
    parser.add_argument('--java-lib-path', required=True, help='Path to jnetpcap native library folder (will auto-detect Linux/Windows)')
    
    # Output options
    parser.add_argument('--flows-out', default='../output', help='Output folder for flow CSVs and predictions (default: ../output)')
    
    # Model options
    parser.add_argument('--models-dir', default='../models', help='Directory containing ML models (default: ../models)')
    parser.add_argument('--model-type', choices=['rf', 'xgb', 'lgb', 'svm', 'iforest', 'kmeans'], 
                       default='rf', help='ML model to use for prediction (default: rf)')
    
    # Logging options  
    parser.add_argument('--log-level', choices=['DEBUG', 'INFO', 'WARNING', 'ERROR'], 
                       default='INFO', help='Logging level (default: INFO)')
    parser.add_argument('--quiet', action='store_true', help='Minimize console output')
    
    args = parser.parse_args()
    
    # Setup logging
    if args.quiet:
        log_level = 'ERROR'
    else:
        log_level = args.log_level
    logger = setup_logging(log_level)
    
    # Validate paths
    flows_out = Path(args.flows_out).resolve()
    jar = Path(args.jar).resolve()
    java_lib = Path(args.java_lib_path).resolve()
    models_dir = Path(args.models_dir).resolve()
    
    # Validate required files
    if not jar.exists():
        logger.error(f"SimpleFlowMeter jar not found: {jar}")
        sys.exit(1)
    if not java_lib.exists():
        logger.error(f"Java library path not found: {java_lib}")
        sys.exit(1)
    if not models_dir.exists():
        logger.error(f"Models directory not found: {models_dir}")
        sys.exit(1)
    
    flows_out.mkdir(parents=True, exist_ok=True)
    
    try:
        # Process based on input mode
        if args.monitor:
            if not args.interface:
                logger.error("--interface required for monitoring mode")
                sys.exit(1)
            logger.info("=== REAL-TIME MONITORING MODE ===")
            logger.info("Perfect for tcpreplay botnet attack simulation!")
            result = monitor_realtime_capture(
                interface=args.interface,
                duration=args.capture_duration,
                flows_out=flows_out,
                jar=jar,
                java_lib=java_lib,
                models_dir=models_dir,
                model_type=args.model_type
            )
            if result:
                logger.info(f"Real-time analysis complete: {result}")
            else:
                logger.warning("No traffic captured during monitoring period")
                
        elif args.batch_dir:
            logger.info("=== BATCH PROCESSING MODE ===")
            batch_dir = Path(args.batch_dir).resolve()
            if not batch_dir.exists():
                logger.error(f"Batch directory not found: {batch_dir}")
                sys.exit(1)
            
            results = process_batch_pcaps(
                pcap_dir=batch_dir,
                flows_out=flows_out,
                jar=jar,
                java_lib=java_lib, 
                models_dir=models_dir,
                model_type=args.model_type
            )
            logger.info(f"Batch processing complete: {len(results)} files processed")
            
        else:
            # Single file processing mode
            if not args.capture_file:
                logger.error("Must specify --capture-file, --monitor, or --batch-dir")
                sys.exit(1)
                
            capture_file = Path(args.capture_file).resolve()
            
            # Create capture file if it doesn't exist
            if not capture_file.exists():
                logger.info(f'{capture_file} not found, attempting to capture {args.capture_duration}s of traffic...')
                try:
                    capture_with_scapy(capture_file, timeout=args.capture_duration, interface=args.interface)
                except Exception as e:
                    logger.warning(f'scapy capture failed: {e}')
                    try:
                        capture_with_tshark(capture_file, duration=args.capture_duration, interface=args.interface)
                    except Exception as e2:
                        logger.error(f'All capture methods failed: {e2}')
                        sys.exit(1)
            else:
                logger.info(f'Processing existing pcap: {capture_file}')
            
            result = process_single_pcap(
                capture_file=capture_file,
                flows_out=flows_out,
                jar=jar,
                java_lib=java_lib,
                models_dir=models_dir,
                model_type=args.model_type
            )
            
            if result:
                logger.info(f"Analysis complete: {result}")
            else:
                logger.error("Processing failed")
                sys.exit(1)
        
        logger.info("=== BOTNET DETECTION COMPLETE ===")
        
    except KeyboardInterrupt:
        logger.info("Operation cancelled by user")
        sys.exit(0)
    except Exception as e:
        logger.error(f"Fatal error: {e}")
        if log_level == 'DEBUG':
            import traceback
            traceback.print_exc()
        sys.exit(1)


if __name__ == '__main__':
    main()
