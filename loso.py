from __future__ import annotations

import numpy as np

from dataset import WindowArrays, fit_standard_scaler, transform_windows


def get_subjects(arrays: WindowArrays) -> list[str]:
    return sorted(np.unique(arrays.subjects).tolist())


def loso_mask(arrays: WindowArrays, test_subject: str) -> tuple[np.ndarray, np.ndarray]:
    test_mask = arrays.subjects == test_subject
    train_mask = ~test_mask
    if not np.any(test_mask):
        raise ValueError(f"Unknown test subject: {test_subject}")
    if not np.any(train_mask):
        raise ValueError("LOSO split needs at least two subjects.")
    return train_mask, test_mask


def make_loso_split(arrays: WindowArrays, test_subject: str):
    train_mask, test_mask = loso_mask(arrays, test_subject)
    train = arrays.subset(train_mask)
    test = arrays.subset(test_mask)

    scaler = fit_standard_scaler(train.X)
    train.X = transform_windows(train.X, scaler)
    test.X = transform_windows(test.X, scaler)
    return train, test, scaler


def iter_loso(arrays: WindowArrays):
    for subject in get_subjects(arrays):
        train, test, scaler = make_loso_split(arrays, subject)
        yield subject, train, test, scaler
