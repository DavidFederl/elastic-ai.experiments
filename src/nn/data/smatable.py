import logging
from pathlib import Path
from typing import Callable

import h5py
import numpy as np
from numpy import load as np_load
from torch import Tensor, from_numpy
from torch.utils.data import Dataset
from torchvision import transforms

logger = logging.getLogger(__name__)


class SmaTable(Dataset):
    def __init__(
        self,
        root: str | Path,
        train: bool = True,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
    ) -> None:
        """SmaTable dataset with leave-a-person-out.

        It splits the dataset into training and test sets based on subjects.
        The first 80% of subjects are used for training, and the remaining 20% are used for testing.

        Args:
            root (str | Path): Root directory of the dataset.
            train (bool, optional): If True, creates dataset from training set, otherwise from test set.
                Defaults to True.
            transform (Callable, optional): A function/transform that takes in a sample and returns a transformed version.
                Defaults to None.
            target_transform (Callable, optional): A function/transform that takes in the target and transforms it.
                Defaults to None.

        Raises:
            RuntimeError: If the dataset folder is not found.

        Returns:
            None
        """
        super().__init__()

        self.root = root if isinstance(root, Path) else Path(root)
        self.root = self.root.joinpath("SmaTable")
        if not self._check_exists(self.root):
            raise RuntimeError("Dataset folder not found!")

        self.train = train
        self.classes = [
            "knock",
            "swipe-down",
            "swipe-left",
            "swipe-right",
            "swipe-up",
            "tap",
        ]
        self.data, self.targets = (
            self._load_train_data() if train else self._load_test_data()
        )
        self.targets = list(map(lambda t: self.classes.index(t), self.targets))
        self.transform = transform
        self.target_transform = target_transform

        logger.info(
            f"Dataset: {self.__class__.__name__} ({'Training' if self.train else 'Test'})"
        )
        logger.debug(f"Total: {len(self.data)} samples")
        logger.debug(f"Classes: {self.classes}")
        logger.debug(
            f"Element Shape: {self.data[0].shape}={self.data[0].numel()} values total"
        )

    def _check_exists(self, root: Path) -> bool:
        if not root.exists():
            return False
        if not root.is_dir():
            return False
        return True

    def _load_data(self) -> tuple[list, list[str]]:
        if self.train:
            return self._load_train_data()
        else:
            return self._load_test_data()

    def _load_train_data(self) -> tuple[list, list[str]]:
        available_test_subjects = sorted(
            subdir for subdir in self.root.iterdir() if subdir.is_dir()
        )
        available_test_subjects = available_test_subjects[
            : int(0.8 * len(available_test_subjects))
        ]
        logger.debug(f"Available Subjects: {available_test_subjects}")

        if len(available_test_subjects) == 0:
            raise RuntimeError("Dataset can't be loaded!")

        data, targets = [], []
        for subject_dir in available_test_subjects:
            for session_dir in [
                session_dir
                for session_dir in subject_dir.iterdir()
                if session_dir.is_dir()
            ]:
                for class_dir in [
                    class_dir
                    for class_dir in session_dir.iterdir()
                    if class_dir.is_dir()
                ]:
                    for sample in [
                        sample for sample in class_dir.iterdir() if sample.is_file()
                    ]:
                        logger.debug(f"Loading: {sample.absolute()}")
                        with np_load(sample.absolute()) as sample_data:
                            data.append(from_numpy(sample_data["x"]))
                        targets.append(sample.parent.name)

        logger.debug(f"Loaded {len(data)} samples")
        return data, targets

    def _load_test_data(self) -> tuple[list, list[str]]:
        available_test_subjects = sorted(
            subdir for subdir in self.root.iterdir() if subdir.is_dir()
        )
        available_test_subjects = available_test_subjects[
            int(0.8 * len(available_test_subjects)) :
        ]
        logger.debug(f"Available Subjects: {available_test_subjects}")

        if len(available_test_subjects) == 0:
            raise RuntimeError("Dataset can't be loaded!")

        data, targets = [], []
        for subject_dir in available_test_subjects:
            for session_dir in [
                session_dir
                for session_dir in subject_dir.iterdir()
                if session_dir.is_dir()
            ]:
                for class_dir in [
                    class_dir
                    for class_dir in session_dir.iterdir()
                    if class_dir.is_dir()
                ]:
                    for sample in [
                        sample for sample in class_dir.iterdir() if sample.is_file()
                    ]:
                        logger.debug(f"Loading: {sample.absolute()}")
                        with np_load(sample.absolute()) as sample_data:
                            data.append(from_numpy(sample_data["x"]))
                        targets.append(sample.parent.name)

        logger.debug(f"Loaded {len(data)} samples")
        return data, targets

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index):
        sample, target = self.data[index], self.targets[index]

        if self.transform is not None:
            sample = self.transform(sample)

        if self.target_transform is not None:
            target = self.target_transform(target)

        return sample, target


class SmaTable_H5(Dataset):
    """SmaTable read from a single H5 file made by `src/tools/dataset_to_h5.py`.

    Create the file with:
        uv run src/tools/dataset_to_h5.py src.nn.data.smatable:SmaTable <storage> --root <root>

    The complete split is loaded into memory on construction and the file is closed
    again. This keeps the dataset safe to use with multiple DataLoader workers.
    """

    def __init__(
        self,
        path: str | Path,
        train: bool = True,
        transform: Callable | None = None,
        target_transform: Callable | None = None,
    ) -> None:
        super().__init__()
        self.transform = transform
        self.target_transform = target_transform
        self.train = train

        split = "train" if train else "test"
        with h5py.File(path, "r") as f:
            self.data: np.ndarray = f[f"{split}/data"][:]
            self.targets: np.ndarray = f[f"{split}/targets"][:]
            self.classes: list[str] = [
                c.decode() if isinstance(c, bytes) else str(c)
                for c in f.attrs.get("classes", [])
            ]

        logger.info(
            f"Dataset: {self.__class__.__name__} ({'Training' if train else 'Test'})"
        )
        logger.debug(f"Total: {len(self.data)} samples")
        logger.debug(f"Classes: {self.classes}")
        logger.debug(
            f"Element Shape: {self.data[0].shape}={self.data[0].size} values total"
        )

    def __len__(self) -> int:
        return len(self.data)

    def __getitem__(self, index: int):
        sample = from_numpy(self.data[index])
        target = int(self.targets[index])
        if self.transform is not None:
            sample = self.transform(sample)
        if self.target_transform is not None:
            target = self.target_transform(target)
        return sample, target


def smatable_trainingset_flattened() -> SmaTable:
    transformations: transforms.Compose = transforms.Compose(
        [
            transforms.Lambda(lambda x: Tensor.flatten(x)),
        ]
    )
    return SmaTable(root="datasets", train=True, transform=transformations)


def smatable_validationset_flattened() -> SmaTable:
    transformations: transforms.Compose = transforms.Compose(
        [
            transforms.Lambda(lambda x: Tensor.flatten(x)),
        ]
    )
    return SmaTable(root="datasets", train=False, transform=transformations)


if __name__ == "__main__":
    logging.basicConfig(
        level=logging.DEBUG,  # Set log level (DEBUG, INFO, WARNING, ERROR, CRITICAL)
        format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",  # Log format
        datefmt="%Y-%m-%d %H:%M:%S",  # Date format
    )
    ds = smatable_trainingset_flattened()
    print(f"data={ds[0][0]} ({ds[0][0].shape})\ntarget={ds[1][0]}")
