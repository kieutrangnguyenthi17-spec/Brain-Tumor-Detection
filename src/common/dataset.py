from pathlib import Path

import pandas as pd
import torch
import yaml
from torch.utils.data import DataLoader, Dataset, WeightedRandomSampler

from src.common.preprocess import preprocess, update_params

ROOT_DIR = Path(__file__).resolve().parents[2]
SPLITS_PATH = ROOT_DIR / "data" / "splits.csv"


def load_config(path):
    with open(ROOT_DIR / path, encoding="utf-8") as f:
        cfg = yaml.safe_load(f)
    update_params(cfg.get("preprocess", {}).get("params", {}))
    return cfg


class BrainMRIDataset(Dataset):
    def __init__(self, split, steps=("crop", "clahe", "denoise"), size=224,
                 mode="gray3", splits_path=SPLITS_PATH):
        df = pd.read_csv(splits_path)
        self.df = df[df["split"] == split].reset_index(drop=True)
        self.split = split
        self.steps = tuple(steps)
        self.size = size
        self.mode = mode
        self.train = (split == "train")     # chỉ augmentation ở tập train

    def __len__(self):
        return len(self.df)

    def __getitem__(self, idx):
        row = self.df.iloc[idx]
        path = ROOT_DIR / row["filepath"]

        x = preprocess(path, steps=self.steps, size=self.size,
                       train=self.train, mode=self.mode)
        y = torch.tensor(row["label_bin"], dtype=torch.float32)
        return x, y

    def class_counts(self):
        """Số ảnh mỗi nhãn: {0: ..., 1: ...}"""
        return self.df["label_bin"].value_counts().to_dict()


def compute_pos_weight(dataset):
    """
    Dùng cho BCEWithLogitsLoss(pos_weight=...).
    pos_weight = số ảnh 0 / số ảnh 1 (< 1 vì lớp 1 chiếm đa số)
    -> giảm trọng số lớp tumor, cân bằng ảnh hưởng của 2 lớp lên loss.
    """
    counts = dataset.class_counts()
    return torch.tensor([counts.get(0, 0) / counts.get(1, 1)], dtype=torch.float32)


def make_balanced_sampler(dataset):
    """Cách khác: lấy mẫu sao cho mỗi batch có tỉ lệ 2 lớp gần 50/50."""
    counts = dataset.class_counts()
    weights = dataset.df["label_bin"].map(lambda y: 1.0 / counts[y]).values
    return WeightedRandomSampler(torch.as_tensor(weights, dtype=torch.double),
                                 num_samples=len(weights), replacement=True)


def build_loaders(cfg):
    p = cfg.get("preprocess", {})
    d = cfg.get("data", {})

    steps = p.get("steps", ["crop", "clahe", "denoise"])
    size = p.get("size", 224)
    mode = p.get("mode", "gray3")
    batch_size = d.get("batch_size", 32)
    num_workers = d.get("num_workers", 0)
    balance = d.get("balance", "pos_weight")   

    datasets = {s: BrainMRIDataset(s, steps, size, mode) for s in ["train", "val", "test"]}

    sampler = None
    if balance == "sampler":
        sampler = make_balanced_sampler(datasets["train"])

    loaders = {
        "train": DataLoader(datasets["train"], batch_size=batch_size,
                            shuffle=(sampler is None), sampler=sampler,
                            num_workers=num_workers),
        "val": DataLoader(datasets["val"], batch_size=batch_size,
                          shuffle=False, num_workers=num_workers),
        "test": DataLoader(datasets["test"], batch_size=batch_size,
                           shuffle=False, num_workers=num_workers),
    }

    info = {
        "datasets": datasets,
        "pos_weight": compute_pos_weight(datasets["train"]) if balance == "pos_weight" else None,
        "counts": {s: ds.class_counts() for s, ds in datasets.items()},
    }
    return loaders, info


if __name__ == "__main__":
    cfg = load_config("configs/base.yaml")
    loaders, info = build_loaders(cfg)
    print("Số ảnh mỗi nhãn:", info["counts"])
    print("pos_weight:", info["pos_weight"])
    x, y = next(iter(loaders["train"]))
    print("Batch:", x.shape, x.dtype, "| nhãn:", y[:8].tolist())