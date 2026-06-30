from __future__ import annotations

import os
import random
from dataclasses import dataclass
from typing import Iterable

import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler


DATASET_ROOT = r"E:\reasearching\Dataset\motion"
WINDOW_SIZE = 50
STRIDE = 10
RANDOM_SEED = 42

STROKE_NAMES = ("backstroke_1", "breaststroke_4", "butterfly_7", "frontcrawl_10")
LABEL_MAP = {name: idx for idx, name in enumerate(STROKE_NAMES)}
IDX_TO_LABEL = {idx: name for name, idx in LABEL_MAP.items()}
FEATURE_COLUMNS = ("Acc_X", "Acc_Y", "Acc_Z", "Gyr_X", "Gyr_Y", "Gyr_Z")


def set_seed(seed: int = RANDOM_SEED) -> None:
    import torch

    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.benchmark = False
    torch.backends.cudnn.deterministic = True


@dataclass(frozen=True)
class WindowSample:
    x: np.ndarray
    y: int
    subject: str
    stroke: str
    source_file: str
    start: int


@dataclass
class WindowArrays:
    X: np.ndarray
    y: np.ndarray
    subjects: np.ndarray
    strokes: np.ndarray
    source_files: np.ndarray
    starts: np.ndarray

    def subset(self, mask: np.ndarray) -> "WindowArrays":
        return WindowArrays(
            X=self.X[mask],
            y=self.y[mask],
            subjects=self.subjects[mask],
            strokes=self.strokes[mask],
            source_files=self.source_files[mask],
            starts=self.starts[mask],
        )


class StrokeWindowDataset:
    def __init__(self, X: np.ndarray, y: np.ndarray):
        import torch

        self.X = torch.as_tensor(X, dtype=torch.float32)
        self.y = torch.as_tensor(y, dtype=torch.long)

    def __len__(self) -> int:
        return int(self.y.shape[0])

    def __getitem__(self, index: int):
        return self.X[index], self.y[index]


def _read_motion_csv(path: str) -> pd.DataFrame:
    try:
        return pd.read_csv(path, encoding="ascii")
    except UnicodeDecodeError:
        return pd.read_csv(path, encoding="utf-8-sig")


def _iter_csv_files(root: str, strokes: Iterable[str] = STROKE_NAMES):
    for stroke in strokes:
        stroke_dir = os.path.join(root, stroke)
        if not os.path.isdir(stroke_dir):
            continue
        for file_name in sorted(os.listdir(stroke_dir)):
            if file_name.lower().endswith(".csv"):
                yield stroke, os.path.join(stroke_dir, file_name)


def _subject_from_file(path: str) -> str:
    return os.path.splitext(os.path.basename(path))[0]


def build_windows(
    root: str = DATASET_ROOT,
    window_size: int = WINDOW_SIZE,
    stride: int = STRIDE,
    strokes: Iterable[str] = STROKE_NAMES,
) -> WindowArrays:
    samples: list[WindowSample] = []

    for stroke, path in _iter_csv_files(root, strokes):
        df = _read_motion_csv(path)
        missing = [col for col in FEATURE_COLUMNS if col not in df.columns]
        if missing:
            raise ValueError(f"{path} is missing columns: {missing}")

        data = df.loc[:, FEATURE_COLUMNS].to_numpy(dtype=np.float32)
        subject = _subject_from_file(path)
        label = LABEL_MAP[stroke]

        for start in range(0, len(data) - window_size + 1, stride):
            samples.append(
                WindowSample(
                    x=data[start : start + window_size],
                    y=label,
                    subject=subject,
                    stroke=stroke,
                    source_file=path,
                    start=start,
                )
            )

    if not samples:
        raise RuntimeError(f"No CSV windows were found under {root}")

    return WindowArrays(
        X=np.stack([s.x for s in samples]).astype(np.float32),
        y=np.asarray([s.y for s in samples], dtype=np.int64),
        subjects=np.asarray([s.subject for s in samples]),
        strokes=np.asarray([s.stroke for s in samples]),
        source_files=np.asarray([s.source_file for s in samples]),
        starts=np.asarray([s.start for s in samples], dtype=np.int64),
    )


def fit_standard_scaler(X_train: np.ndarray) -> StandardScaler:
    scaler = StandardScaler()
    scaler.fit(X_train.reshape(-1, X_train.shape[-1]))
    return scaler


def transform_windows(X: np.ndarray, scaler: StandardScaler) -> np.ndarray:
    shape = X.shape
    return scaler.transform(X.reshape(-1, shape[-1])).reshape(shape).astype(np.float32)


def create_dataloader(
    X: np.ndarray,
    y: np.ndarray,
    batch_size: int = 64,
    shuffle: bool = False,
    num_workers: int = 0,
    pin_memory: bool | None = None,
):
    import torch
    from torch.utils.data import DataLoader

    if pin_memory is None:
        pin_memory = torch.cuda.is_available()
    dataset = StrokeWindowDataset(X, y)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=shuffle,
        num_workers=num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )


def describe_arrays(arrays: WindowArrays) -> dict:
    return {
        "num_windows": int(len(arrays.y)),
        "window_shape": tuple(arrays.X.shape[1:]),
        "subjects": sorted(np.unique(arrays.subjects).tolist()),
        "class_counts": {
            IDX_TO_LABEL[int(label)]: int(count)
            for label, count in zip(*np.unique(arrays.y, return_counts=True))
        },
    }


if __name__ == "__main__":
    data = build_windows()
    print(describe_arrays(data))
