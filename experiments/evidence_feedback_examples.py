"""Display every changed reach or 1-FP detection when feedback uses the original verifier."""

import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.collections import LineCollection
import numpy as np
import openslide
import pandas as pd

from .cam17_score import truth_at_tile_centers
from .cam17plus_cohort import freeze
from .evidence_feedback import OUT, PREDICTIONS
from .field_segmentation_score import whole_truth
from .field_verifier_pilot import development
from pmf.lesion_search import round_sizes


def main():
    lesions = pd.read_csv(OUT/"per_lesion.csv")
    arms = ("static_verifier","adaptive_verifier")
    key = ["role","slide_id","component"]
    pairs = lesions[lesions.arm.isin(arms)].pivot(index=key,columns="arm",values=["reached","detected_1fp"])
    changed = pairs.index[(pairs.reached[arms[0]] != pairs.reached[arms[1]]) |
                          (pairs.detected_1fp[arms[0]] != pairs.detected_1fp[arms[1]])]
    frame = development().set_index("slide_id",drop=False)
    fig,axes = plt.subplots(len(changed),2,squeeze=False,figsize=(6.8,3.1*len(changed)+.65),layout="constrained")
    record = []
    for line,(role,sid,focus) in enumerate(changed):
        row = frame.loc[sid]
        labels, eligible = truth_at_tile_centers(row)
        if focus not in eligible:
            raise ValueError("Illustrated focus absent from the reference")
        with np.load(PREDICTIONS/(sid+".npz")) as z:
            grid = z["grid"]
            meta = json.loads(z["metadata"].item())
            gt, _ = whole_truth(row,meta)
            matched = grid[labels == focus]
            side = max(5, int(np.max(np.ptp(matched, axis=0)))+3)
            middle = (matched.min(axis=0) + matched.max(axis=0))//2
            start = np.clip(middle-side//2,0,np.floor(np.array([meta["height_um"],meta["width_um"]])/128)-side).astype(int)
            stop = start + side
            width = side*128
            spacing = np.array([meta["mpp_x"],meta["mpp_y"]])
            with openslide.OpenSlide(row.image_path) as slide:
                level = slide.get_best_level_for_downsample(1./np.sqrt(spacing.prod()))
                origin = np.floor(start[::-1]*128/spacing).astype(int)
                size = np.ceil(width/(spacing*slide.level_downsamples[level])).astype(int)
                rgb = np.asarray(slide.read_region(tuple(origin),level,tuple(size)).convert("RGB"))
            expert = gt[start[0]*16:stop[0]*16,start[1]*16:stop[1]*16]
            coordinates = (np.arange(side*16)+.5)*8
            ends = np.cumsum(round_sizes(len(grid),10))
            for col,route in enumerate(("static","adaptive")):
                ids,source = z[route],z[route+"_source"]
                ax = axes[line,col]
                ax.imshow(rgb,extent=(0,width,width,0))
                local = grid[ids]-start
                tiles = local[((local>=0)&(local<side)).all(axis=1)][:,::-1]
                box = np.array([[0,0],[0,1],[1,1],[1,0],[0,0]])
                ax.add_collection(LineCollection((tiles[:,None,:]+box)*128,colors="#21589e",linewidths=.7,alpha=.85))
                if expert.any() and not expert.all():
                    ax.contour(coordinates,coordinates,expert,levels=[.5],colors=["#00684a"],linewidths=1.4)
                hits = np.flatnonzero(labels[ids] == focus)
                for pos in hits:
                    src = int(source[pos])
                    x,y = (local[pos,::-1]+.5)*128
                    ax.scatter(x,y,s=36 if src<0 else 70,marker="o" if src<0 else "*",
                               facecolor="white" if src<0 else "#ffb300",edgecolor="#222",linewidth=.75,zorder=4)
                    record.append(dict(role=role,slide_id=sid,component=focus,route=route,tile=int(ids[pos]),
                        round=int(np.searchsorted(ends,pos,side="right")+1),feedback_source=src,
                        source_matches_same_focus=bool(src>=0 and labels[src]==focus)))
                evaluation = lesions[(lesions.slide_id==sid)&(lesions.component==focus)&lesions.arm.eq(arms[col])].iloc[0]
                if len(hits) != evaluation.observed_centers:
                    raise ValueError("Displayed support differs from scored support")
                status = "detected" if evaluation.detected_1fp else "undetected"
                ax.set(xlim=(0,width),ylim=(width,0),xticks=[],yticks=[],xlabel=f"{len(hits)} matched tile centers  ·  {status}")
                if not col:
                    ax.set_ylabel(f"{sid}  ·  focus {focus}\n{evaluation.area_mm2:.3f} mm²",fontsize=9)
                    ax.plot([16,144],[width-20]*2,lw=2.5,color="#141414")
                    ax.text(16,width-28,"128 µm",fontsize=7,backgroundcolor="white")
                if not line:
                    ax.set_title(("Static PMF","Feedback PMF")[col])
    fig.supxlabel("Blue squares show observed tiles. Green outlines show expert tumor.\n"
                  "Dots mark matched centers. Gold stars mark matched centers selected by feedback.\n"
                  "Detection uses the original verifier at the empirical 1 FP/slide point.",fontsize=8.5)
    for ext in ("pdf","png"):
        fig.savefig(OUT/("changed_foci."+ext),dpi=165)
    plt.close(fig)
    freeze(OUT/"changed_focus_tiles.csv",pd.DataFrame(record).to_csv(index=False).encode())


if __name__ == "__main__":
    main()
