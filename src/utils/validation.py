"""
Time-Series Cross-Validation & Data Leakage Prevention
Authored by: Aditya (70% Component)

Implements:
1. PurgedWalkForwardCV: Expanding or rolling walk-forward temporal splits
   with explicit purge_window (removes training observations whose 5-day forward
   labels overlap into the test fold) and embargo_window (prevents serial
   correlation leakage at fold boundaries).
"""

from typing import Iterator, Optional, Tuple
import numpy as np
import pandas as pd


class PurgedWalkForwardCV:
    """
    Time-series-aware Walk-Forward Cross-Validator with Purging and Embargo.

    Unlike standard K-Fold (which shuffles time and leaks future regimes into
    the past), PurgedWalkForwardCV enforces strict chronological ordering:
        [ Train Fold (0 .. t_train_end) ] --(Purge + Embargo Gap)--> [ Test Fold (t_test_start .. t_test_end) ]
    """

    def __init__(
        self,
        n_splits: int = 5,
        purge_window: int = 5,
        embargo_window: int = 5,
        min_train_size: Optional[int] = None,
        rolling_window: Optional[int] = None,
    ) -> None:
        if n_splits < 2:
            raise ValueError("n_splits must be at least 2.")
        self.n_splits = n_splits
        self.purge_window = purge_window
        self.embargo_window = embargo_window
        self.min_train_size = min_train_size
        self.rolling_window = rolling_window

    def split(
        self, X: pd.DataFrame | np.ndarray, y: Optional[pd.Series | np.ndarray] = None
    ) -> Iterator[Tuple[np.ndarray, np.ndarray]]:
        """
        Yields (train_indices, test_indices) for each chronological fold.
        """
        n_samples = len(X)
        gap = self.purge_window + self.embargo_window

        # Reserve initial minimum training block + n_splits test blocks
        fold_size = n_samples // (self.n_splits + 1)
        if fold_size <= gap:
            raise ValueError(
                f"Dataset too small ({n_samples} rows) for {self.n_splits} splits with gap={gap}."
            )

        initial_train_end = self.min_train_size if self.min_train_size else fold_size

        for k in range(self.n_splits):
            test_start = initial_train_end + k * fold_size
            if k == self.n_splits - 1:
                test_end = n_samples
            else:
                test_end = min(test_start + fold_size, n_samples)

            if test_start >= n_samples:
                break

            # Purge & Embargo: training must end strictly `gap` bars before test_start
            train_end = max(0, test_start - gap)
            if self.rolling_window is not None:
                train_start = max(0, train_end - self.rolling_window)
            else:
                train_start = 0

            if train_end - train_start < 30:
                continue

            train_idx = np.arange(train_start, train_end)
            test_idx = np.arange(test_start, test_end)
            yield train_idx, test_idx

    def get_n_splits(self) -> int:
        return self.n_splits
