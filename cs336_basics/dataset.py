import logging
from pathlib import Path

import numpy as np
import torch

logger = logging.getLogger(__name__)


class MemoryMappedDataset:
    """
    Dataset wrapper for memory-mapped numpy arrays containing token IDs.
    Handles loading data from disk and providing batches of (input, target) pairs at given start indices.
    The samples of each step are given by sample_indices(), a pure function of (seed, step).
    """

    def __init__(
        self,
        path: str | Path,
        context_length: int,
        seed: int,
        device: str = "cpu",
    ):
        """
        Initialize the dataset.

        Args:
            path: Path to the numpy file containing token IDs
            context_length: Length of context window (sequence length) for each sample
            seed: Seed of the deterministic data order given by sample_indices()
            device: Device to load tensors to (default: "cpu")
        """
        self.path = path
        self.context_length = context_length
        self.seed = seed
        self.device = device

        logger.info(f"Loading data from {path} ...")
        self.ds = np.load(path, mmap_mode="r")
        self.total_length = len(self.ds)
        logger.info(f"Dataset loaded with {self.total_length:,} tokens")

    def __len__(self) -> int:
        """Return the number of valid samples in the dataset."""
        return self.total_length - self.context_length

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a single sample at index idx.

        Args:
            idx: Index between 0 and len(self)-1

        Returns:
            Tuple of (input_tensor, target_tensor), each of shape (context_length,)
            Both tensors are on self.device
        """
        chunk = self.ds[idx : idx + self.context_length + 1]
        # Copy to avoid issues with memory-mapped array views (astype copies), and widen the on-disk
        # dtype (e.g. uint16) to int64
        chunk = chunk.astype(np.int64)
        inputs = torch.from_numpy(chunk[:-1]).to(self.device)
        targets = torch.from_numpy(chunk[1:]).to(self.device)
        return inputs, targets

    def sample_indices(self, step: int, num_samples: int) -> torch.Tensor:
        """
        Deterministic sample start indices for a step: a pure function of (seed, step), so the data order is
        reproducible, independent of micro-batch size, and exactly resumable from a checkpoint.
        """
        rng = np.random.default_rng([self.seed, step])
        return torch.from_numpy(rng.integers(0, len(self), size=num_samples, dtype=np.int64))

    def get_batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get a batch of samples starting at the given indices.

        Args:
            indices: Start indices of shape (batch_size,), e.g. from sample_indices()

        Returns:
            Tuple of (batch_inputs, batch_targets)
            - batch_inputs: shape (batch_size, context_length)
            - batch_targets: shape (batch_size, context_length)
            Both tensors are on self.device
        """
        batch_size = len(indices)
        batch_inputs = torch.empty(
            (batch_size, self.context_length),
            dtype=torch.long,
            device=self.device,
        )
        batch_targets = torch.empty(
            (batch_size, self.context_length),
            dtype=torch.long,
            device=self.device,
        )

        for i, idx in enumerate(indices):
            inputs, targets = self.__getitem__(idx.item())
            batch_inputs[i] = inputs
            batch_targets[i] = targets

        return batch_inputs, batch_targets


def save_sft_dataset(path: str | Path, input_ids: np.ndarray, loss_mask: np.ndarray, lengths: np.ndarray) -> None:
    """Save SFT examples in the directory layout read by MemoryMappedSFTDataset (one `.npy` file per array)."""
    directory = Path(path)
    directory.mkdir(parents=True, exist_ok=True)
    np.save(directory / "input_ids.npy", input_ids)
    np.save(directory / "loss_mask.npy", loss_mask)
    np.save(directory / "lengths.npy", lengths)


class MemoryMappedSFTDataset:
    """
    Dataset of padded supervised fine-tuning examples, as written by `prepare_sft_qa.py` (see save_sft_dataset()):
    a directory of `.npy` files, memory-mapped like MemoryMappedDataset (except the small `lengths` array):
    - `input_ids.npy` (N, W) token ids, padded after each example,
    - `loss_mask.npy` (N, W) bool, True on the tokens the model must predict (e.g. the answer and the final `</s>`),
    - `lengths.npy` (N,) number of real tokens of each example.
    Exposes the same API as MemoryMappedDataset. Targets that must not be trained on (prompt and padding) are set
    to IGNORE_INDEX, which the trainer passes as `ignore_index` to torch.nn.CrossEntropyLoss.
    """

    IGNORE_INDEX = -100

    def __init__(
        self,
        path: str | Path,
        context_length: int,
        seed: int,
        device: str = "cpu",
        pad_multiple: int = 64,
    ):
        """
        Args:
            path: Directory containing `input_ids.npy`, `loss_mask.npy` and `lengths.npy`
            context_length: Maximum model sequence length; examples must have at most context_length + 1 tokens
            seed: Seed of the deterministic data order given by sample_indices()
            device: Device to load tensors to (default: "cpu")
            pad_multiple: Batches are trimmed to their longest example rounded up to a multiple of this value (capped
                at context_length), which saves compute on short examples with only a few distinct shapes.
        """
        self.path = path
        self.context_length = context_length
        self.seed = seed
        self.device = device
        self.pad_multiple = pad_multiple

        logger.info(f"Loading SFT data from {path} ...")
        directory = Path(path)
        self.input_ids = np.load(directory / "input_ids.npy", mmap_mode="r")
        self.loss_mask = np.load(directory / "loss_mask.npy", mmap_mode="r")
        # Small (one value per example) and read at every batch, so it is loaded in memory.
        self.lengths = np.load(directory / "lengths.npy").astype(np.int64)
        if self.input_ids.shape != self.loss_mask.shape or len(self.lengths) != len(self.input_ids):
            raise ValueError(f"{path}: input_ids, loss_mask and lengths have inconsistent shapes")
        if len(self.lengths) == 0:
            raise ValueError(f"{path} contains no examples")
        if self.lengths.max() > context_length + 1:
            raise ValueError(f"{path} has examples longer than context_length + 1 ({context_length + 1}) tokens")
        # Number of real tokens, used to report the number of epochs.
        self.total_length = int(self.lengths.sum())
        logger.info(f"SFT dataset loaded with {len(self):,} examples ({self.total_length:,} tokens)")

    def __len__(self) -> int:
        """Return the number of examples in the dataset."""
        return len(self.lengths)

    def sample_indices(self, step: int, num_samples: int) -> torch.Tensor:
        """
        Deterministic example indices for a step: a pure function of (seed, step), so the data order is
        reproducible, independent of micro-batch size, and exactly resumable from a checkpoint.
        """
        rng = np.random.default_rng([self.seed, step])
        return torch.from_numpy(rng.integers(0, len(self), size=num_samples, dtype=np.int64))

    def get_batch(self, indices: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """
        Get the examples at the given indices.

        Returns:
            Tuple of (batch_inputs, batch_targets), each of shape (batch_size, T) with T <= context_length.
            Targets are the inputs shifted by one, with IGNORE_INDEX where the loss mask is False.
            Both tensors are on self.device
        """
        idx = indices.cpu().numpy()
        # A sequence of L tokens gives L - 1 (input, target) pairs.
        longest = int(self.lengths[idx].max()) - 1
        seq_len = min(-(-longest // self.pad_multiple) * self.pad_multiple, self.context_length)
        ids = self.input_ids[idx, : seq_len + 1].astype(np.int64)
        mask = self.loss_mask[idx, 1 : seq_len + 1]
        targets = np.where(mask, ids[:, 1:], self.IGNORE_INDEX)
        inputs = torch.from_numpy(ids[:, :-1]).to(self.device)
        return inputs, torch.from_numpy(targets).to(self.device)
