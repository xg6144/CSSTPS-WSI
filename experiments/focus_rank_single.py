"""Run one fixed focus-ranking model on a raw WSI and read only that model's 20x tiles."""

from argparse import ArgumentParser
from io import BytesIO
from pathlib import Path
import hashlib
import json
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.focus_selection import select_parents, select_within_parents
from pmf.lesion_evaluation import peak_indices
from pmf.whole_grid_field import child_slots
from pmf.wsi import build_tissue_grid
from .cam17plus_cohort import freeze
from .field_segmentation import pyramid
from .focus_rank_cohort import STUDY
from .focus_rank_fit import linear
from .focus_rank_predict import ARMS, PREDS, Inference
from .whole_grid_data import OUTPUT, manifest, normalize
from .whole_grid_timing import SlideReader


@torch.inference_mode()
def run(model, image, arm, destination):
    torch.cuda.synchronize(model.device)
    start = time.perf_counter()
    meta, arrays, _ = build_tissue_grid(image)
    grid, parents = arrays["high_grid_rc"], arrays["parent_indices"]
    reader = SlideReader(image,meta,arrays,model.encoder,model.device)
    try:
        low = normalize(reader.encode("low",np.arange(meta["low_tiles"])),"low",model.stats)
        regional = linear(low,model.models[arm.removesuffix("_pmf")]).cpu().numpy()
        batches = select_parents(grid,parents,regional)
        if arm.endswith("_pmf"):
            slots = torch.as_tensor(child_slots(grid),device=model.device,dtype=torch.long)
            _, _, morphology = model.field(low,torch.as_tensor(parents,device=model.device),slots,morphology=True)
            local = linear(morphology,model.models["verifier"]).cpu().numpy()
            batches = select_within_parents(grid,parents,batches,local)
        selected = np.concatenate(batches)
        reads, scores, bits = [], [], []
        for start_idx in range(0,len(selected),64):
            chunk = selected[start_idx:start_idx+64]
            pixels = torch.stack(list(reader.pool.map(lambda i: reader.tile("high",i),chunk))).to(model.device)
            reads.extend(chunk.tolist())
            with torch.autocast(model.device.type,dtype=torch.bfloat16):
                levels = pyramid(model.encoder,pixels)
                embedding = model.encoder.avgpool(levels[-1].flatten(2)).flatten(1).half()
                logits = model.decoder([v.half().float() for v in levels], (64,64))
            scores.append(linear(normalize(embedding,"high",model.stats),model.models["verifier"]).cpu().numpy())
            masks = F.avg_pool2d(logits.float().sigmoid(),4)[:,0] >= .5
            bits.append(np.packbits(masks.flatten(1).cpu().numpy(),axis=1))
    finally:
        reader.close()
    np.testing.assert_array_equal(reads,selected)
    scores, bits = np.concatenate(scores), np.concatenate(bits)
    peaks = peak_indices(grid,selected,scores)
    xy = arrays["high_xy_level0"][selected[peaks]] + 64./np.array([meta["mpp_x"],meta["mpp_y"]])
    payload = BytesIO()
    np.savez_compressed(payload,model=model.token,arm=arm,slide=image.stem,grid=grid,
        acquired=selected,acquired_detector_scores=scores,tumor_8um_packed=bits,
        detection_indices=selected[peaks],detection_xy_level0=xy,detection_scores=scores[peaks],metadata=json.dumps(meta))
    destination.parent.mkdir(parents=True,exist_ok=True)
    freeze(destination,payload.getvalue())
    torch.cuda.synchronize(model.device)
    return time.perf_counter()-start


def benchmark(model):
    frame = manifest("dev54").set_index("slide_id")
    sids = json.loads((OUTPUT/"design.json").read_text())["timing"]
    output = STUDY/"single_policy"
    result = []
    for sid in sids:
        arms = ("enriched_direct","enriched_focus","enriched_focus_pmf")
        order = sorted(arms,key=lambda arm: hashlib.sha256((sid+arm).encode()).digest())
        for arm in order:
            path = output/(sid+"_"+arm+".npz")
            seconds = run(model,Path(frame.loc[sid,"image_path"]),arm,path)
            with np.load(path) as z, np.load(PREDS/(sid+".npz")) as joint:
                np.testing.assert_array_equal(z["acquired"],joint[arm])
                ix = np.searchsorted(joint["union"],z["acquired"])
                max_error = float(np.abs(z["acquired_detector_scores"] - joint["scores"][ix]).max())
                reference_mask = np.unpackbits(joint["bits"][ix],axis=1)
                mask = np.unpackbits(z["tumor_8um_packed"],axis=1)
                result.append(dict(slide_id=sid,arm=arm,seconds=seconds,actual_reads=len(ix),candidates=len(joint["grid"]),
                    max_logit_difference=max_error,mask_pixel_disagreements=int((mask!=reference_mask).sum()),
                    total_mask_pixels=mask.size))
    # Timings are measurements of this run, including output serialization, with checkpoint loading excluded.
    dest = output/"timings.csv"
    if not dest.exists():
        freeze(dest,pd.DataFrame(result).to_csv(index=False).encode())


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("action",choices=("raw","benchmark"))
    parser.add_argument("--image",type=Path)
    parser.add_argument("--output",type=Path)
    parser.add_argument("--arm",choices=ARMS,default="enriched_focus_pmf")
    parser.add_argument("--device",default="cuda:0")
    args = parser.parse_args()
    if args.action == "raw" and (args.image is None or args.output is None):
        parser.error("raw requires --image and --output")
    model = Inference(args.device)
    if args.action == "benchmark":
        benchmark(model)
    else:
        print(f"{run(model,args.image,args.arm,args.output):.3f} seconds")
