import logging
import torch
from torch import nn, Tensor
from torch.nn import functional as F

from lightning_patchcore.feature_extractor import FeatureExtractor

logger = logging.getLogger(__name__)


class FeatureEmbedder(nn.Module):

    def __init__(
        self,
        backbone: str,
        layers: list[str],
        n_features: int | None = None,
    ) -> None:
        super().__init__()

        self.layers = layers
        self.n_features = n_features

        # Feature extractor
        self.feature_extractor = FeatureExtractor(backbone, layers)

        # pooler for features
        self.feature_pooler = torch.nn.AvgPool2d(3, 1, 1)

        # check n_features
        self.n_features_max = sum(self.feature_extractor.out_dims)
        if n_features is None:
            # If n_features is not specified, use all features
            self.n_features = self.n_features_max
        else:
            # If n_features is specified, check if it is valid
            if n_features > self.n_features_max:
                msg = (
                    f"n_features ({n_features}) cannot be greater than "
                    f"the number of features in the model "
                    f"({self.n_features_max})."
                )
                raise ValueError(msg)

        logger.info(
            f"Using {self.n_features} features out of "
            "{self.n_features_max} available features."
        )

    def forward(self, x: Tensor) -> tuple[int, int, int, Tensor]:

        # Extract features from the backbone
        with torch.no_grad():
            features = self.feature_extractor(x)

        # Pool features
        features = {
            layer: self.feature_pooler(feature) for layer, feature in features.items()
        }

        # Generate embedding
        embedding = features[self.layers[0]]
        for layer in self.layers[1:]:
            layer_embedding = features[layer]
            layer_embedding = F.interpolate(
                layer_embedding,
                size=embedding.shape[-2:],
                mode="bilinear",
            )
            embedding = torch.cat((embedding, layer_embedding), 1)

        # Shape of embedding: (batch_size, n_features_max, height, width)
        batch_size, _, height, width = embedding.shape

        # Reshape embedding to (batch_size, height * width, n_features)
        embedding_size = embedding.size(1)
        embedding = embedding.permute(0, 2, 3, 1).reshape(-1, embedding_size)

        return batch_size, height, width, embedding
