"""Dataset and DataLoaders built from data/splits.csv."""
import numpy as np
import pandas as pd
import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset

from src.preprocess import preprocess


class CellDataset(Dataset):
    def __init__(self, split: str, size: int = 128, csv: str = "data/splits.csv"):
        df = pd.read_csv(csv)
        self.df = df[df.split == split].reset_index(drop=True)
        self.size = size
        self.augment = split == "train"

    def __len__(self):
        return len(self.df)

    def __getitem__(self, i):
        row = self.df.iloc[i]
        with Image.open(row.path) as img:
            x = preprocess(img, self.size)
        if self.augment:  # random flip and 90-degree rotation
            if torch.rand(1).item() < 0.5:
                x = x[:, :, ::-1]
            x = np.rot90(x, int(torch.randint(4, (1,))), axes=(1, 2))
        return torch.from_numpy(x.copy()), torch.tensor(float(row.label))


def make_loaders(size: int = 128, batch_size: int = 64, num_workers: int = 2):
    return {
        split: DataLoader(
            CellDataset(split, size),
            batch_size=batch_size,
            shuffle=split == "train",
            num_workers=num_workers,
        )
        for split in ("train", "val", "test")
    }


if __name__ == "__main__":
    x, y = next(iter(make_loaders()["train"]))
    print(x.shape, x.dtype, x.min().item(), x.max().item())
    print(y[:8])
