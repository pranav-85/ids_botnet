import os
import argparse
import logging
import json
import numpy as np
import joblib
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import LabelEncoder
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from tqdm import tqdm

from data_loader import load_processed_data


class CNN(nn.Module):
    def __init__(self, input_channels=1, seq_len=100):
        super(CNN, self).__init__()

        self.conv1 = nn.Conv1d(input_channels, 64, kernel_size=5, padding=2)
        self.conv2 = nn.Conv1d(64, 128, kernel_size=5, padding=2)
        self.conv3 = nn.Conv1d(128, 256, kernel_size=3, padding=1)
        self.pool = nn.MaxPool1d(2)
        self.dropout = nn.Dropout(0.3)

        conv_out_len = seq_len // 8 if seq_len >= 8 else 1  # if 3 poolings (stride=2)
        self.fc1 = nn.Linear(256 * conv_out_len, 128)
        self.fc2 = nn.Linear(128, 1)

    def forward(self, x):
        x = F.relu(self.conv1(x))
        x = self.pool(x)
        x = F.relu(self.conv2(x))
        x = self.pool(x)
        x = F.relu(self.conv3(x))
        x = self.pool(x)
        x = x.view(x.size(0), -1)
        x = self.dropout(F.relu(self.fc1(x)))
        return torch.sigmoid(self.fc2(x)).squeeze(1)


class NumpyDataset(Dataset):
    def __init__(self, X, y):
        self.X = X.astype(np.float32)
        self.y = y.astype(np.float32)

    def __len__(self):
        return len(self.X)

    def __getitem__(self, idx):
        return self.X[idx], self.y[idx]


def ensure_label_encoding(y_train, y_test, models_dir):
    # If labels are strings, encode them and save encoder
    if y_train.dtype.type is np.str_ or y_train.dtype == object:
        le = LabelEncoder()
        combined = np.concatenate([y_train.astype(str), y_test.astype(str)])
        le.fit(combined)
        y_train_enc = le.transform(y_train.astype(str))
        y_test_enc = le.transform(y_test.astype(str))
        joblib.dump(le, os.path.join(models_dir, 'label_encoder.pkl'))
        return y_train_enc.astype(np.float32), y_test_enc.astype(np.float32), le
    else:
        return y_train.astype(np.float32), y_test.astype(np.float32), None


def train(args):
    logging.basicConfig(level=logging.INFO, format='%(asctime)s %(levelname)s %(message)s')
    logger = logging.getLogger('cnn_train')

    device = torch.device('cuda' if (args.use_gpu and torch.cuda.is_available()) else 'cpu')
    logger.info(f'Using device: {device}')

    processed_dir = Path(args.data_dir).resolve()
    models_dir = Path(args.models_dir).resolve()
    results_dir = Path(args.results_dir).resolve()
    models_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    # Load data using shared data loader
    logger.info('Loading processed data via data_loader.load_processed_data...')
    data = load_processed_data(args.data_dir)
    X_train = data['X_train']
    X_test = data['X_test']
    y_train = data['y_train']
    y_test = data['y_test']
    label_encoder = data.get('label_encoder', None)

    # If loader didn't provide an encoder but labels are strings, encode them
    if label_encoder is None and (y_train.dtype.type is np.str_ or y_train.dtype == object):
        y_train, y_test, label_encoder = ensure_label_encoding(y_train, y_test, models_dir)
    else:
        # If loader returned a LabelEncoder instance, persist it to models_dir for deployment
        try:
            if label_encoder is not None:
                joblib.dump(label_encoder, os.path.join(models_dir, 'label_encoder.pkl'))
                logger.info(f"Saved label encoder to: {os.path.join(models_dir, 'label_encoder.pkl')}")
        except Exception as e:
            logger.warning(f"Could not save label encoder: {e}")

    # Reshape X to (N, channels=1, seq_len=features)
    seq_len = X_train.shape[1]
    X_train = X_train.reshape((-1, 1, seq_len)).astype(np.float32)
    X_test = X_test.reshape((-1, 1, seq_len)).astype(np.float32)

    train_ds = NumpyDataset(X_train, y_train)
    test_ds = NumpyDataset(X_test, y_test)

    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=0)
    test_loader = DataLoader(test_ds, batch_size=args.batch_size, shuffle=False, num_workers=0)

    # Model
    model = CNN(input_channels=1, seq_len=seq_len).to(device)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    criterion = nn.BCELoss()

    best_f1 = 0.0
    history = {'train_loss': [], 'val_f1': [], 'val_acc': []}

    for epoch in range(1, args.epochs + 1):
        model.train()
        running_loss = 0.0
        with tqdm(train_loader, desc=f'Epoch {epoch}/{args.epochs}', unit='batch') as pbar:
            for X_batch, y_batch in pbar:
                X_batch = torch.tensor(X_batch).to(device)
                y_batch = torch.tensor(y_batch).to(device)

                optimizer.zero_grad()
                outputs = model(X_batch)
                loss = criterion(outputs, y_batch)
                loss.backward()
                optimizer.step()

                running_loss += loss.item() * X_batch.size(0)
                pbar.set_postfix({'loss': f'{loss.item():.4f}'})

        epoch_loss = running_loss / len(train_ds)
        history['train_loss'].append(epoch_loss)

        # Validation
        model.eval()
        y_preds = []
        y_trues = []
        with torch.no_grad():
            for X_batch, y_batch in test_loader:
                X_batch = torch.tensor(X_batch).to(device)
                outputs = model(X_batch)
                probs = outputs.detach().cpu().numpy()
                preds = (probs >= 0.5).astype(int)
                y_preds.extend(preds.tolist())
                y_trues.extend(y_batch.tolist())

        val_acc = accuracy_score(y_trues, y_preds)
        val_f1 = f1_score(y_trues, y_preds)
        history['val_acc'].append(val_acc)
        history['val_f1'].append(val_f1)

        logger.info(f'Epoch {epoch}: train_loss={epoch_loss:.4f}, val_acc={val_acc:.4f}, val_f1={val_f1:.4f}')

        # Save best
        if val_f1 > best_f1:
            best_f1 = val_f1
            model_path = models_dir / 'cnn_model.pth'
            torch.save(model.state_dict(), model_path)
            logger.info(f'Saved best model to {model_path} (f1={best_f1:.4f})')

    # Save history
    with open(results_dir / 'cnn_history.json', 'w') as f:
        json.dump(history, f, indent=2)

    # Final evaluation
    logger.info('Final evaluation on test set')
    final_metrics = {'best_f1': best_f1, 'history': history}
    with open(results_dir / 'cnn_results.json', 'w') as f:
        json.dump(final_metrics, f, indent=2)

    logger.info('Training completed')


def parse_args():
    parser = argparse.ArgumentParser(description='Train CNN on processed data')
    parser.add_argument('--data-dir', default='../data/processed')
    parser.add_argument('--models-dir', default='../models')
    parser.add_argument('--results-dir', default='../results')
    parser.add_argument('--epochs', type=int, default=10)
    parser.add_argument('--batch-size', type=int, default=64)
    parser.add_argument('--lr', type=float, default=1e-3)
    parser.add_argument('--use-gpu', action='store_true', help='Use GPU if available')
    return parser.parse_args()


if __name__ == '__main__':
    args = parse_args()
    train(args)



