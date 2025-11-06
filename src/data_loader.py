"""Data loader for processed datasets
Provides a single function load_processed_data that returns numpy arrays and metadata.
"""
import os
import pickle
import numpy as np
from pathlib import Path
from sklearn.preprocessing import LabelEncoder


def _ensure_numeric_labels(y, metadata=None):
    """Ensure labels are numeric. If they are strings, encode them to integers.

    Returns (y_encoded, encoder) where encoder may be None if no encoding was necessary.
    """
    # numpy array
    if hasattr(y, 'dtype') and np.issubdtype(y.dtype, np.number):
        return y, None

    # Try to map common labels
    unique = np.unique(y)
    if set(unique) <= {0, 1}:
        return y.astype(int), None

    # If labels are strings like 'Benign'/'Botnet', map them
    known_map = None
    if set(unique) >= {"Benign", "Botnet"} or set(unique) <= set(["Benign", "Botnet"]):
        known_map = {"Benign": 0, "Botnet": 1}

    if known_map:
        vectorized = np.vectorize(lambda v: known_map.get(v, v))
        try:
            encoded = vectorized(y).astype(int)
            return encoded, None
        except Exception:
            pass

    # Fall back to LabelEncoder
    le = LabelEncoder()
    encoded = le.fit_transform(y)
    return encoded, le


def load_processed_data(data_dir=None, allow_pickle=True):
    """Load processed train/test data and metadata.

    Args:
        data_dir: path to processed data (defaults to ../data/processed)
        allow_pickle: passed to np.load

    Returns:
        dict with keys: X_train, X_test, y_train, y_test, metadata, label_encoder (optional)
    """
    if data_dir is None:
        data_dir = os.path.join(os.path.dirname(os.path.dirname(__file__)), '..', 'data', 'processed')

    data_dir = Path(data_dir).resolve()
    if not data_dir.exists():
        raise FileNotFoundError(f"Processed data directory not found: {data_dir}")

    # Load arrays
    X_train = np.load(os.path.join(data_dir, 'X_train.npy'), allow_pickle=allow_pickle)
    X_test = np.load(os.path.join(data_dir, 'X_test.npy'), allow_pickle=allow_pickle)
    y_train = np.load(os.path.join(data_dir, 'y_train.npy'), allow_pickle=allow_pickle)
    y_test = np.load(os.path.join(data_dir, 'y_test.npy'), allow_pickle=allow_pickle)

    # Load metadata if exists
    metadata = None
    meta_path = os.path.join(data_dir, 'data_metadata.pkl')
    if os.path.exists(meta_path):
        try:
            with open(meta_path, 'rb') as f:
                metadata = pickle.load(f)
        except Exception:
            metadata = None

    # Ensure labels are numeric
    label_encoder = None
    y_train_enc, le_train = _ensure_numeric_labels(y_train, metadata)
    y_test_enc, le_test = _ensure_numeric_labels(y_test, metadata)

    # If the two encoders are different (LabelEncoder objects), prefer combined LabelEncoder
    if le_train is None and le_test is None:
        label_encoder = None
    else:
        # When one or both used LabelEncoder, fit a combined LabelEncoder for consistency
        try:
            from sklearn.preprocessing import LabelEncoder
            le = LabelEncoder()
            combined = np.concatenate([y_train, y_test]).astype(str)
            le.fit(combined)
            y_train_enc = le.transform(y_train.astype(str))
            y_test_enc = le.transform(y_test.astype(str))
            label_encoder = le
        except Exception:
            # fallback to previously encoded
            label_encoder = le_train or le_test

    return {
        'X_train': X_train,
        'X_test': X_test,
        'y_train': y_train_enc,
        'y_test': y_test_enc,
        'metadata': metadata,
        'label_encoder': label_encoder
    }


if __name__ == '__main__':
    # simple smoke test when invoked directly
    try:
        print('Loading processed data from ../data/processed')
        data = load_processed_data()
        print('Shapes:', data['X_train'].shape, data['X_test'].shape)
        print('Labels unique:', np.unique(data['y_train']), np.unique(data['y_test']))
    except Exception as e:
        print('Error loading data:', e)
