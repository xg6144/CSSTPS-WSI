"""Illustrate two paired errors using the sealed observations, expert outline and original H&E."""

from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import openslide
import pandas as pd
from scipy.ndimage import uniform_filter

from .cam17_score import evaluation_components
from .cam17plus_cohort import RAW, XMLS, freeze, load_cohort, xml_polygons
from .cam17plus_paired_errors import OUT
from .cam17plus_predict import destination
from .cam17plus_score import center_labels, rasterize


ARMS = ("refreshed", "coarse")
TILE = 128
SIDE = 5  # physical width of each displayed window, in 20x tiles


def selected_examples():
    events = pd.read_csv(OUT / "test_lesion_trace.csv").pivot(index=["slide_id", "component"], columns="policy")
    examples = events[events.detected_1fp.coarse & ~events.reached.refreshed & events.parent_entered.refreshed]
    sid, component = examples.sort_index().index[0]
    footprint = pd.read_csv(OUT / "test_normal_footprint.csv")
    area = footprint.pivot(index="slide_id", columns="policy", values="exclusive_fp_pixels")
    normal = (area.refreshed - area.coarse).idxmax()
    return [(sid, int(component)), (normal, None)]


def crop_data(row, component):
    predictions = {}
    for arm in ARMS:
        with np.load(destination(row.slide_id, arm), allow_pickle=False) as z:
            grid = z["high_grid_rc"].astype(int)
            selected = z["acquired"]
            bits = np.unpackbits(z["tumor_8um_packed"], axis=1).reshape(-1, 16, 16)
            predictions[arm] = (grid[selected], bits)
    with openslide.OpenSlide(str(RAW / row.image_key)) as slide:
        spacing = np.array([float(slide.properties[k]) for k in
                            (openslide.PROPERTY_NAME_MPP_X, openslide.PROPERTY_NAME_MPP_Y)])
        labels = np.zeros(len(grid), int)
        truth = matching = None
        if component is not None:
            with ZipFile(XMLS) as xmls:
                truth = rasterize(xml_polygons(xmls.read(row.xml_member)), slide.dimensions, spacing)
            matching, eligible = evaluation_components(truth, 8., 8.)
            if component not in eligible:
                raise ValueError("The illustrated lesion must belong to the evaluation set")
            xy = np.floor(grid[:, ::-1] * TILE / spacing) + TILE / (2 * spacing)
            labels = center_labels(matching, xy, spacing)
            middle = np.rint(grid[labels == component].mean(axis=0)).astype(int)
        else:
            counts = np.zeros(tuple(grid.max(0) + 1), dtype=np.float64)
            for arm, sign in zip(ARMS, (1, -1)):
                rc, maps = predictions[arm]
                counts[tuple(rc.T)] += sign * maps.sum(axis=(1, 2))
            window = uniform_filter(counts, size=SIDE, mode="constant")
            middle = np.array(np.unravel_index(window.argmax(), window.shape))
        max_start = np.floor(np.asarray(slide.dimensions)[::-1] * spacing[::-1] / TILE).astype(int) - SIDE
        start = np.clip(middle - SIDE // 2, 0, max_start)
        x0, y0 = start[::-1] * TILE
        width = SIDE * TILE
        level = slide.get_best_level_for_downsample(1. / np.sqrt(spacing.prod()))
        origin = np.floor(np.array([x0, y0]) / spacing).astype(int)
        size = np.ceil(width / (slide.level_downsamples[level] * spacing)).astype(int)
        rgb = np.asarray(slide.read_region(tuple(origin), level, tuple(size)).convert("RGB"))
    bounds = tuple(slice(t * 16, (t + SIDE) * 16) for t in start)
    local = {}
    for arm, (rc, bits) in predictions.items():
        inside = ((rc >= start) & (rc < start + SIDE)).all(axis=1)
        local[arm] = rc[inside] - start, bits[inside]
    focus = grid[labels == component] - start if component is not None else np.empty((0, 2), int)
    return rgb, local, focus, start, truth[bounds] if truth is not None else None, (
        matching[bounds] == component if matching is not None else None)


def outline(ax, binary, color, style):
    if binary is not None and binary.any() and not binary.all():
        coord = (np.arange(SIDE * 16) + .5) * 8
        ax.contour(coord, coord, binary, levels=[.5], colors=[color], linewidths=1.3, linestyles=[style])


def report():
    cohort = load_cohort().set_index("slide_id", drop=False)
    fig, axes = plt.subplots(2, 3, figsize=(10.6, 7.9), layout="constrained")
    records = []
    for line, (sid, component) in enumerate(selected_examples()):
        rgb, local, focus, start, truth, matching = crop_data(cohort.loc[sid], component)
        width = SIDE * TILE
        extent = (0, width, width, 0)
        for col, arm in enumerate((None, *ARMS)):
            ax = axes[line, col]
            ax.imshow(rgb, extent=extent)
            if arm is not None:
                locations, masks = local[arm]
                segments, hits = [], 0
                forecast = np.zeros((SIDE * 16, SIDE * 16), bool)
                for (r, c), mask in zip(locations, masks):
                    vertices = np.array([[c,r],[c+1,r],[c+1,r+1],[c,r+1],[c,r]]) * TILE
                    segments.append(vertices)
                    if component is not None and (focus == [r, c]).all(axis=1).any():
                        hits += 1
                        ax.scatter((c+.5)*TILE, (r+.5)*TILE, s=40, marker="o",
                                   facecolor="#ffbf3c", edgecolor="black", linewidth=.7, zorder=4)
                    forecast[16*r:16*(r+1), 16*c:16*(c+1)] = mask
                ax.add_collection(LineCollection(segments, colors="#284c86", linewidths=.95))
                if component is None:
                    overlay = np.zeros((*forecast.shape, 4))
                    overlay[forecast] = [1., .34, .02, .74]
                    ax.imshow(overlay, extent=extent, interpolation="nearest")
                caption = (f"{hits} matched tile centers" if component is not None else
                           f"{forecast.sum()*64e-6:.3f} mm² predicted tumor")
                records.append(dict(slide_id=sid, component=component, policy=arm, x0_um=start[1]*TILE,
                    y0_um=start[0]*TILE, width_um=width, observed_tiles=len(locations),
                    acquired_lesion_centers=hits if component is not None else None,
                    predicted_pixels_in_crop=int(forecast.sum())))
            else:
                caption = sid.replace("_", " ")
            outline(ax, matching, "#5c2874", "dashed")
            outline(ax, truth, "#006d58", "solid")
            ax.set(xlim=(0, width), ylim=(width, 0), aspect="equal")
            ax.set_xticks([])
            ax.set_yticks([])
            ax.set_xlabel(caption, fontsize=10)
            if col == 0:
                ax.plot([22, 150], [width-24]*2, color="black", linewidth=3)
                ax.text(22, width-35, "128 µm", fontsize=8, bbox=dict(fc="white", ec="none", alpha=.8, pad=1))
            if line == 0:
                ax.set_title(("H&E and reference", "PMF", "Direct 5× selector")[col], fontweight="bold")
        axes[line, 0].set_ylabel(("Missed micrometastasis", "Negative slide")[line], fontweight="bold")
    fig.suptitle("Where the same high-resolution budget was spent", fontsize=15)
    fig.supxlabel("Blue outlines show acquired 20× tiles.  Green shows the expert contour.  Dashed purple shows the lesion-matching region.\n"
                  "Gold dots mark acquired centers matched to the focus.  Orange shows false-positive pixels on the negative slide.",
                  fontsize=9)
    for ext in ("pdf", "png"):
        fig.savefig(OUT / f"paired_error_examples.{ext}", dpi=170)
    plt.close(fig)
    freeze(OUT/"example_regions.csv", pd.DataFrame(records).to_csv(index=False).encode())


if __name__ == "__main__":
    report()
