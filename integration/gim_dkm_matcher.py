import torch
import numpy as np
import logging
import warnings
from pathlib import Path
import cv2
import torchvision.transforms.functional as F

from .matcher_base import DetectorFreeMatcherBase
from ..thirdparty.gim.networks.dkm.models.model_zoo.DKMv3 import DKMv3

logger = logging.getLogger("dim")

def read_image(path, grayscale=False):
    if grayscale:
        mode = cv2.IMREAD_GRAYSCALE
    else:
        mode = cv2.IMREAD_COLOR
    image = cv2.imread(str(path), mode)
    if image is None:
        raise ValueError(f"Cannot read image {path}.")
    if not grayscale and len(image.shape) == 3:
        image = image[:, :, ::-1]  # BGR to RGB
    return image

def resize_image(image, size, interp):
    if interp.startswith("cv2_"):
        interp = getattr(cv2, "INTER_" + interp[len("cv2_") :].upper())
        h, w = image.shape[:2]
        if interp == cv2.INTER_AREA and (w < size[0] or h < size[1]):
            interp = cv2.INTER_LINEAR
        resized = cv2.resize(image, size, interpolation=interp)
    else:
        raise ValueError(f"Unknown interpolation {interp}.")
    return resized

def preprocess(
    image: np.ndarray, grayscale: bool = False, resize_max: int = None, dfactor: int = 8
):
    image = image.astype(np.float32, copy=False)
    size = image.shape[:2][::-1]
    scale = np.array([1.0, 1.0])

    if resize_max:
        scale = resize_max / max(size)
        if scale < 1.0:
            size_new = tuple(int(round(x * scale)) for x in size)
            image = resize_image(image, size_new, "cv2_area")
            scale = np.array(size) / np.array(size_new)

    if grayscale:
        assert image.ndim == 2, image.shape
        image = image[None]
    else:
        image = image.transpose((2, 0, 1))  # HxWxC to CxHxW
    image = torch.from_numpy(image / 255.0).float()

    size_new = tuple(map(lambda x: int(x // dfactor * dfactor), image.shape[-2:]))
    image = F.resize(image, size=size_new)
    scale = np.array(size) / np.array(size_new)[::-1]
    return image, scale

def get_padding_size(image, width, height):
    orig_height, orig_width = image.shape[-2:]
    if orig_width > width:
        width = orig_width
    if orig_height > height:
        height = orig_height
    pad_left = (width - orig_width) // 2
    pad_right = width - orig_width - pad_left
    pad_top = (height - orig_height) // 2
    pad_bottom = height - orig_height - pad_top
    return orig_width, orig_height, pad_left, pad_right, pad_top, pad_bottom

logger = logging.getLogger(__name__)

class GimDkmMatcher(DetectorFreeMatcherBase):

    _default_conf = {
        "weights_path": "gim/weights/gim_dkm_100h.ckpt",
        "max_keypoints": 2000,
        "width": 896,
        "height": 672,
        "device": "cuda",
    }
    required_inputs = []

    def __init__(self, config={}) -> None:
        super().__init__(config)
        self._load_model()

    def _load_model(self):
        """Загрузка модели DKMv3"""
        device = self._device

        weights_path = self._default_conf.get("weights_path")

        self.model = DKMv3(
            weights=None,
            h=self._default_conf.get("height", 672),
            w=self._default_conf.get("width", 896),
        )
        state_dict = torch.load(weights_path, map_location="cpu")
        if "state_dict" in state_dict.keys():
            state_dict = state_dict["state_dict"]
        for k in list(state_dict.keys()):
            if k.startswith("model."):
                state_dict[k.replace("model.", "", 1)] = state_dict.pop(k)
            if "encoder.net.fc" in k:
                state_dict.pop(k)
        self.model.load_state_dict(state_dict)

        self.model = self.model.eval().to(self._device)
        logger.info(f"DKMv3 loaded on {self._device}")

    def _match_pairs(
        self, feature_path: Path, img0_path: Path, img1_path: Path
    ) -> np.ndarray:
        image0 = read_image(str(img0_path))
        image1 = read_image(str(img1_path))

        image0 = self._resize_image(self._quality, image0)
        image1 = self._resize_image(self._quality, image1)

        image0, scale0 = preprocess(image0)
        image1, scale1 = preprocess(image1)

        image0 = image0.to(self._device)[None]
        image1 = image1.to(self._device)[None]

        width = self._default_conf.get("width", 896)
        height = self._default_conf.get("height", 672)
        max_keypoints = self._default_conf.get("max_keypoints", 5000)
        """"
        orig_width0, orig_height0, pad_left0, pad_right0, pad_top0, pad_bottom0 = (
            get_padding_size(image0, width, height)
        )
        orig_width1, orig_height1, pad_left1, pad_right1, pad_top1, pad_bottom1 = (
            get_padding_size(image1, width, height)
        )

        image0_ = torch.nn.functional.pad(
            image0, (pad_left0, pad_right0, pad_top0, pad_bottom0)
        )
        image1_ = torch.nn.functional.pad(
            image1, (pad_left1, pad_right1, pad_top1, pad_bottom1)
        )
        """
        import torch.nn.functional as tF
        image0_ = tF.interpolate(image0, size=(height, width), mode='bilinear', align_corners=False)
        image1_ = tF.interpolate(image1, size=(height, width), mode='bilinear', align_corners=False)
        orig_width0, orig_height0 = width, height
        orig_width1, orig_height1 = width, height
        pad_left0, pad_right0, pad_top0, pad_bottom0 = (0,0,0,0)
        pad_left1, pad_right1, pad_top1, pad_bottom1 = (0,0,0,0)

        import gc
        gc.collect()
        torch.cuda.empty_cache()
        torch.cuda.synchronize()

        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            dense_matches, dense_certainty = self.model.match(image0_, image1_)
            sparse_matches, mconf = self.model.sample(
                dense_matches, dense_certainty, max_keypoints
            )

        height0, width0 = image0_.shape[-2:]
        height1, width1 = image1_.shape[-2:]

        kpts0 = sparse_matches[:, :2]
        kpts0 = torch.stack(
            (width0 * (kpts0[:, 0] + 1) / 2, height0 * (kpts0[:, 1] + 1) / 2), dim=-1
        )
        kpts1 = sparse_matches[:, 2:]
        kpts1 = torch.stack(
            (width1 * (kpts1[:, 0] + 1) / 2, height1 * (kpts1[:, 1] + 1) / 2), dim=-1
        )

        kpts0 -= kpts0.new_tensor((pad_left0, pad_top0))[None]
        kpts1 -= kpts1.new_tensor((pad_left1, pad_top1))[None]

        mask_ = (
            (kpts0[:, 0] > 0)
            & (kpts0[:, 1] > 0)
            & (kpts1[:, 0] > 0)
            & (kpts1[:, 1] > 0)
        )
        mask_ = (
            mask_
            & (kpts0[:, 0] <= (orig_width0 - 1))
            & (kpts1[:, 0] <= (orig_width1 - 1))
            & (kpts0[:, 1] <= (orig_height0 - 1))
            & (kpts1[:, 1] <= (orig_height1 - 1))
        )

        mconf = mconf[mask_]
        kpts0 = kpts0[mask_]
        kpts1 = kpts1[mask_]

        mkpts0 = kpts0.cpu().numpy() * scale0[0]
        mkpts1 = kpts1.cpu().numpy() * scale1[0]

        # Ресайз к оригинальному размеру изображения
        mkpts0 = self._resize_keypoints(self._quality, mkpts0)
        mkpts1 = self._resize_keypoints(self._quality, mkpts1)

        # Создание массива матчей
        matches0 = np.arange(mkpts0.shape[0])
        matches = np.hstack((matches0.reshape((-1, 1)), matches0.reshape((-1, 1))))

        img0_name = img0_path.name
        img1_name = img1_path.name
        # Сохранение в HDF5
        matches = self._update_features_h5(
            feature_path,
            img0_name,
            img1_name,
            mkpts0,
            mkpts1,
            matches,
        )

        return matches

    def _match_by_tile(
        self,
        feature_path: Path,
        img0: Path,
        img1: Path,
        method: None,
        select_unique: bool = True,
    ) -> np.ndarray:
        """
        Тайлинг не поддерживается для DKM, так как это плотный детекторно-свободный метод.
        """
