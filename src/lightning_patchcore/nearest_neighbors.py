import torch
from torch import nn

__all__ = [
    "NearestNeighbors",
]


class NearestNeighbors(nn.Module):
    def __init__(self, n_neighbors: int):
        super().__init__()
        self.n_neighbors = n_neighbors

    def forward(
        self,
        embedding: torch.Tensor,
        memory_bank: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:

        # Compute distances between embedding and memory bank
        distances = self.euclidean_dist(embedding, memory_bank)

        if self.n_neighbors == 1:
            # when n_neighbors is 1, speed up computation by using min instead of topk
            patch_scores, locations = distances.min(1)
        else:
            patch_scores, locations = distances.topk(
                k=self.n_neighbors, largest=False, dim=1
            )

        return patch_scores, locations

    def euclidean_dist(self, x: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        x_norm = x.pow(2).sum(dim=-1, keepdim=True)  # |x|
        y_norm = y.pow(2).sum(dim=-1, keepdim=True)  # |y|
        # row distance can be rewritten as sqrt(|x| - 2 * x @ y.T + |y|.T)
        res = (
            x_norm - 2 * torch.matmul(x, y.transpose(-2, -1)) + y_norm.transpose(-2, -1)
        )

        return res.clamp_min_(0).sqrt_()
