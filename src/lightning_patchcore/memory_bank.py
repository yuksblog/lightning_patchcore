import logging
from torch import nn
import torch

from lightning_patchcore.k_center_greedy import KCenterGreedy


logger = logging.getLogger(__name__)


class MemoryBank(nn.Module):

    def __init__(
        self,
        coreset_sampling_ratio: float = 0.1,
    ) -> None:
        super().__init__()

        self.coreset_sampling_ratio = coreset_sampling_ratio

        self.register_buffer("memory_bank", torch.empty(0))
        self.memory_bank: torch.Tensor

    def subsample_embedding(self, embedding: torch.Tensor) -> None:
        # Coreset Subsampling
        sampler = KCenterGreedy(
            embedding=embedding, sampling_ratio=self.coreset_sampling_ratio
        )
        coreset = sampler.sample_coreset()
        self.memory_bank = coreset

    def _load_from_state_dict(self, state_dict: dict, prefix: str, *args) -> None:

        # # Resize the tensors in the state_dict to match the expected shapes
        self.memory_bank.resize_(state_dict[f"{prefix}memory_bank"].shape)

        # Call the parent method to load the state_dict
        super()._load_from_state_dict(state_dict, prefix, *args)
