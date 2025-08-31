from torch import nn, Tensor

__all__ = [
    "AnomalyMapGenerator",
]


class AnomalyMapGenerator(nn.Module):
    def __init__(self):
        super().__init__()

    def forward(
        self, batch_size: int, height: int, width: int, patch_scores: Tensor
    ) -> Tensor:

        # reshape to batch dimension
        patch_scores = patch_scores.reshape((batch_size, -1))

        # reshape to w, h
        anomaly_map = patch_scores.reshape((batch_size, 1, width, height))

        return anomaly_map
