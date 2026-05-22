import os
import numpy as np
import pandas as pd
import torch
from torch.utils.data import Dataset, DataLoader
from sklearn.preprocessing import StandardScaler

DATA_DIR = os.path.dirname(os.path.abspath(__file__))

DATASET_CONFIG = {
    "ETTh1": {"file": "ETTh1.csv", "borders": [8640, 11520, 14400]},
    "ETTm1": {"file": "ETTm1.csv", "borders": [34560, 46080, 57600]},
    "Electricity": {"file": "electricity.csv", "borders": [18317, 21044, 26304]},
    "Weather": {"file": "weather.csv", "borders": [36792, 42336, 52696]},
}


class TimeSeriesDataset(Dataset):
    def __init__(self, dataset_name, split, seq_len, pred_len, mode, scaler=None):
        cfg = DATASET_CONFIG[dataset_name]
        filepath = os.path.join(DATA_DIR, cfg["file"])

        df = pd.read_csv(filepath)
        if "date" in df.columns:
            df = df.drop(columns=["date"])
        elif df.columns[0].lower() in ("date", "datetime", "timestamp"):
            df = df.drop(columns=[df.columns[0]])

        data = df.values.astype(np.float32)

        train_end, val_end, test_end = cfg["borders"]

        if split == "train":
            s_start, s_end = 0, train_end
        elif split == "val":
            s_start, s_end = train_end - seq_len, val_end
        else:
            s_start, s_end = val_end - seq_len, test_end

        if scaler is None:
            self.scaler = StandardScaler()
            self.scaler.fit(data[:train_end])
        else:
            self.scaler = scaler

        data_scaled = self.scaler.transform(data)

        if mode == "S":
            data_scaled = data_scaled[:, -1:]

        self.data = data_scaled[s_start:s_end]
        self.seq_len = seq_len
        self.pred_len = pred_len
        self.n_variates = self.data.shape[1]
        self.n_samples = len(self.data) - seq_len - pred_len + 1

    def __len__(self):
        return max(0, self.n_samples)

    def __getitem__(self, idx):
        x = self.data[idx:idx + self.seq_len]
        y = self.data[idx + self.seq_len:idx + self.seq_len + self.pred_len]
        return torch.tensor(x, dtype=torch.float32), torch.tensor(y, dtype=torch.float32)


def create_dataloaders(dataset_name, seq_len, pred_len, mode, batch_size, num_workers=4):
    train_ds = TimeSeriesDataset(dataset_name, "train", seq_len, pred_len, mode)
    val_ds = TimeSeriesDataset(dataset_name, "val", seq_len, pred_len, mode, scaler=train_ds.scaler)
    test_ds = TimeSeriesDataset(dataset_name, "test", seq_len, pred_len, mode, scaler=train_ds.scaler)

    enc_in = train_ds.n_variates

    common = dict(num_workers=num_workers, pin_memory=True, persistent_workers=num_workers > 0)
    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=True, **common)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common)
    test_loader = DataLoader(test_ds, batch_size=batch_size, shuffle=False, drop_last=False, **common)

    return train_loader, val_loader, test_loader, enc_in
