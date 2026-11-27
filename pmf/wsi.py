"""Physical, annotation-free tissue grids and lazy OpenSlide patch reads."""

from pathlib import Path
import math

import cv2
import numpy as np
import openslide
from PIL import Image
import torch
from torch.utils.data import Dataset


def spatial_coordinates(xy_um: np.ndarray, width_um: float, height_um: float,
                        mpp: float, fov_um: float) -> np.ndarray:
    centers = xy_um + fov_um / 2
    coords = np.empty((len(xy_um), 5), dtype=np.float32)
    coords[:, :2] = (2 * centers - np.array([width_um, height_um])) / max(width_um, height_um)
    coords[:, 2] = math.log2(mpp / 0.5)
    coords[:, 3:] = math.log2(fov_um / 128.)
    return coords


def build_tissue_grid(path: str | Path, min_tissue_fraction: float = .10,
                      thumbnail_side: int = 2048) -> tuple[dict, dict[str, np.ndarray], Image.Image]:
    """No lesion annotation or slide label participates in candidate selection."""
    with openslide.OpenSlide(str(path)) as slide:
        width, height = slide.dimensions
        try:
            mpp_x = float(slide.properties[openslide.PROPERTY_NAME_MPP_X])
            mpp_y = float(slide.properties[openslide.PROPERTY_NAME_MPP_Y])
        except (KeyError, ValueError) as exc:
            raise ValueError(f"Missing physical pixel spacing: {path}") from exc
        thumbnail = slide.get_thumbnail((thumbnail_side, thumbnail_side)).convert("RGB")
        metadata = {"width": width, "height": height, "mpp_x": mpp_x, "mpp_y": mpp_y,
                    "level_dimensions": [list(x) for x in slide.level_dimensions],
                    "level_downsamples": list(slide.level_downsamples),
                    "width_um": width * mpp_x, "height_um": height * mpp_y,
                    "thumbnail_width": thumbnail.width, "thumbnail_height": thumbnail.height,
                    "min_tissue_fraction": min_tissue_fraction, "high_mpp": .5, "low_mpp": 2.,
                    "tile_pixels": 256, "encoder_input_pixels": 224}
    rgb = np.asarray(thumbnail).astype(np.float32) / 255
    maximum, minimum = rgb.max(-1), rgb.min(-1)
    saturation = (maximum - minimum) / np.maximum(maximum, 1e-6)
    tissue = ((saturation > .05) & (rgb.mean(-1) < .97) & (maximum > .05)).astype(np.uint8)
    # Closing preserves small tissue islands; no component-size removal or lesion mask.
    tissue = cv2.morphologyEx(tissue, cv2.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    integral = cv2.integral(tissue, sdepth=cv2.CV_64F)
    cols = math.ceil(metadata["width_um"] / 128.)
    rows = math.ceil(metadata["height_um"] / 128.)
    grid_y, grid_x = np.mgrid[:rows, :cols]
    xy_um = np.stack((grid_x.ravel(), grid_y.ravel()), axis=-1).astype(np.float64) * 128
    scale = np.array([thumbnail.width / metadata["width_um"], thumbnail.height / metadata["height_um"]])
    p0 = np.floor(xy_um * scale).astype(np.int64)
    p1 = np.ceil((xy_um + 128) * scale).astype(np.int64)
    p0 = np.clip(p0, 0, [thumbnail.width, thumbnail.height])
    p1 = np.clip(p1, 0, [thumbnail.width, thumbnail.height])
    area = integral[p1[:, 1], p1[:, 0]] - integral[p0[:, 1], p1[:, 0]] - integral[p1[:, 1], p0[:, 0]] + integral[p0[:, 1], p0[:, 0]]
    denominator = np.maximum((p1[:, 0] - p0[:, 0]) * (p1[:, 1] - p0[:, 1]), 1)
    fractions = area / denominator
    selected = fractions >= min_tissue_fraction
    high_xy_um = xy_um[selected]
    high_rc = np.stack((grid_y.ravel(), grid_x.ravel()), -1)[selected].astype(np.int32)
    if not len(high_xy_um):
        raise ValueError(f"No tissue candidates found: {path}")
    low_cols = math.ceil(cols / 4)
    parent_key = (high_rc[:, 0] // 4) * low_cols + high_rc[:, 1] // 4
    unique_parent, parent_indices = np.unique(parent_key, return_inverse=True)
    low_rc = np.stack((unique_parent // low_cols, unique_parent % low_cols), -1).astype(np.int32)
    low_xy_um = low_rc[:, ::-1].astype(np.float64) * 512
    native_mpp = np.array([mpp_x, mpp_y])
    arrays = {
        "low_coordinates": spatial_coordinates(low_xy_um, metadata["width_um"], metadata["height_um"], 2., 512.),
        "high_coordinates": spatial_coordinates(high_xy_um, metadata["width_um"], metadata["height_um"], .5, 128.),
        "low_xy_level0": np.floor(low_xy_um / native_mpp).astype(np.int64),
        "high_xy_level0": np.floor(high_xy_um / native_mpp).astype(np.int64),
        "low_grid_rc": low_rc, "high_grid_rc": high_rc,
        "parent_indices": parent_indices.astype(np.int64),
        "tissue_fraction": fractions[selected].astype(np.float32),
    }
    metadata.update({"low_tiles": len(low_xy_um), "high_tiles": len(high_xy_um),
                     "high_grid_cols": cols, "high_grid_rows": rows})
    return metadata, arrays, thumbnail


class WSITileDataset(Dataset):
    def __init__(self, path: str | Path, xy_level0: np.ndarray, metadata: dict, target_mpp: float):
        self.path = str(path)
        self.xy = xy_level0
        self.metadata = metadata
        self.target_mpp = target_mpp
        self.slide = None

    def __len__(self):
        return len(self.xy)

    def __getitem__(self, index):
        if self.slide is None:
            self.slide = openslide.OpenSlide(self.path)
        native = math.sqrt(self.metadata["mpp_x"] * self.metadata["mpp_y"])
        level = self.slide.get_best_level_for_downsample(self.target_mpp / native)
        ds = self.slide.level_downsamples[level]
        fov_um = 256 * self.target_mpp
        size = (math.ceil(fov_um / self.metadata["mpp_x"] / ds),
                math.ceil(fov_um / self.metadata["mpp_y"] / ds))
        region = self.slide.read_region(tuple(int(x) for x in self.xy[index]), level, size)
        rgb = Image.new("RGB", region.size, "white")
        rgb.paste(region, mask=region.getchannel("A"))
        # Full field of view is retained; no CenterCrop.
        rgb = rgb.resize((224, 224), Image.Resampling.BILINEAR)
        values = torch.from_numpy(np.array(rgb, dtype=np.uint8)).permute(2, 0, 1).float().div_(255)
        values.sub_(torch.tensor([.485, .456, .406])[:, None, None]).div_(torch.tensor([.229, .224, .225])[:, None, None])
        return values

    def __getstate__(self):
        state = dict(self.__dict__)
        state["slide"] = None
        return state

    def close(self):
        if self.slide is not None:
            self.slide.close()
            self.slide = None
