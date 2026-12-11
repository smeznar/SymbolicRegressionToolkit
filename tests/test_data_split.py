"""Tests for SRToolkit.dataset.data_split."""

import numpy as np
import pytest

from SRToolkit.dataset import DataSplit, SampleSource


class TestDataSplit:
    def test_x_and_y_return_the_stored_arrays(self):
        """X and y return the stored "X" and "y" arrays, not copies. (clause)"""
        X = np.arange(6.0).reshape(3, 2)
        y = np.array([7.0, 8.0, 9.0])
        split = DataSplit(arrays={"X": X, "y": y})
        assert split.X is X
        assert split.y is y

    def test_y_is_none_without_targets(self):
        """y is None without a "y" array; other arrays are kept. (clause)"""
        grid = np.linspace(0.0, 1.0, 4)
        split = DataSplit(arrays={"X": np.zeros((4, 1)), "grid": grid})
        assert split.y is None
        assert split.arrays["grid"] is grid

    def test_data_source_defaults_to_none_and_keeps_given_source(self):
        """data_source defaults to None and keeps a given source. (clause)"""
        arrays = {"X": np.zeros((5, 1))}
        src = SampleSource(n_samples=5, seed=1)
        assert DataSplit(arrays=arrays).data_source is None
        assert DataSplit(arrays=arrays, data_source=src).data_source is src

    def test_x_missing_raises_key_error(self):
        """X on a split without an "X" array raises KeyError. (detail)"""
        # Decided: no special handling; accessing X needs an "X" entry.
        split = DataSplit(arrays={"grid": np.zeros(3)})
        with pytest.raises(KeyError, match="X"):
            split.X
