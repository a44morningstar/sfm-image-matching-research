import numpy as np
from .extractor_base import ExtractorBase


class GimDkmExtractor(ExtractorBase):
    """
    Экстрактор-заглушка для GIM DKM.
    Реальная "экстракция" происходит в матчере.
    """

    _default_conf = {}
    required_inputs = []
    grayscale = False
    as_float = False

    def __init__(self, config):
        super().__init__(config)

    def _extract(self, image: np.ndarray) -> dict:
        """
        Extract features from an image. This is called by ` extract ` method to extract features from the image. This method must be implemented by subclasses.

        Args:
            image: A NumPy array of shape ( height width 3 )

        Returns:
            A dictionary of extracted features
        """

        return {
            "keypoints": np.empty((0, 2), dtype=np.float32),
            "descriptors": np.empty((0, 128), dtype=np.float32),
            "scores": np.empty((0,), dtype=np.float32),
        }
    def _frame2tensor(self, image: np.ndarray, device: str = "cuda"):
        return
