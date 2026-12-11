"""A set of named arrays held by a [Dataset][SRToolkit.dataset.dataset.Dataset].

A dataset keeps its data as [DataSplit][SRToolkit.dataset.data_split.DataSplit]s: the data the
search runs on, an optional held-out test split
([Dataset.test][SRToolkit.dataset.dataset.Dataset]), and any extra data for your own
measures ([Dataset.aux_data][SRToolkit.dataset.dataset.Dataset]). All of them are saved,
cached and shared together with the dataset.
"""

from dataclasses import dataclass, field

import numpy as np

from SRToolkit.dataset.data_source import DataSource


@dataclass
class DataSplit:
    """Named arrays forming one split of a dataset, with an optional source to regenerate them.

    Attributes:
        arrays: Mapping of array name to array, conventionally ``"X"`` of shape
            ``(n_samples, n_features)`` and, if there are targets, ``"y"`` of shape
            ``(n_samples,)``. Extra data for your own measures may hold any other arrays.
        data_source: Where the arrays can be regenerated from (e.g. a seeded
            [SampleSource][SRToolkit.dataset.data_source.SampleSource], which uses the owning
            dataset's samplers and ground truth). With a source, the arrays are not saved with
            the dataset and are regenerated on load, so give one only for arrays it
            reproduces. Without one, the arrays are saved with the dataset.

    See Also:
        - [Dataset][SRToolkit.dataset.dataset.Dataset]: holds the train, test and aux splits.
        - [HoldoutMetric][SRToolkit.evaluation.result_augmentation.HoldoutMetric]: scores
          models on a held-out split.

    Examples:
        >>> split = DataSplit(arrays={"X": np.zeros((3, 2)), "y": np.zeros(3)})
        >>> split.X.shape
        (3, 2)
        >>> DataSplit(arrays={"X": np.zeros((3, 2))}).y is None
        True
    """

    arrays: dict[str, np.ndarray]
    data_source: DataSource | None = field(default=None)

    @property
    def X(self) -> np.ndarray:
        """The ``"X"`` array."""
        return self.arrays["X"]

    @property
    def y(self) -> np.ndarray | None:
        """The ``"y"`` array, or ``None`` if this split has no ``"y"`` array."""
        return self.arrays.get("y")
