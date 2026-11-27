"""Joint PMF research inference on a raw WSI, with explicit observation support and 8-µm masks."""

import argparse
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F

from pmf.encoder import load_ctranspath, sha256_file
from pmf.lesion_evaluation import peak_indices
from pmf.lesion_search import SearchContext, round_sizes
from pmf.segmentation import ObservedROIDecoder
from pmf.whole_grid_field import coverage_order, observe
from pmf.wsi import build_tissue_grid
from .cam17_cohort import EXTERNAL
from .field_segmentation import SEG, pyramid
from .first_lesion import coarse_model, load_discovery, verifier
from .first_lesion_dense import adapted_head
from .train import atomic_json
from .whole_grid_data import ENCODER, OUTPUT, ROOT, local_teacher, manifest, normalize, statistics
from .whole_grid_field import load_field
from .whole_grid_heads import forward, model_for
from .whole_grid_timing import SlideReader


DECODERS = ("original", "boundary-hard", "boundary-hard-fixed", "boundary-random", "boundary-random-fixed")
SPARSE_POLICIES = ("coverage", "coarse", "refreshed", "diverse", "first_lesion")


class JointInference:
    def __init__(self, device, detector="hard", decoder="original"):
        self.device = torch.device(device)
        if self.device.type != "cuda":
            raise ValueError("The released BF16 encoder pipeline was validated on CUDA")
        torch.set_num_threads(1)
        torch.backends.cuda.matmul.allow_tf32 = False
        weights = ROOT / "weights/ctranspath/ctranspath.pth"
        if sha256_file(weights) != ENCODER:
            raise ValueError("Encoder provenance mismatch")
        self.encoder = load_ctranspath(weights, device=self.device)
        self.field = load_field("mask7", self.device)
        self.teacher = local_teacher("mask7", self.device)
        if detector not in ("original", "hard") or decoder not in DECODERS:
            raise ValueError("Unknown detector or segmentation decoder")
        self.detector_name, self.decoder_name = detector, decoder
        self.ranker = verifier(self.device) if detector == "hard" else self.teacher
        self.coarse = None
        self.discovery = None
        self.stats = statistics(self.device)
        self.decoder = ObservedROIDecoder(width=32).to(self.device).eval()
        dense_lock = json.loads((SEG / "lock.json").read_text())
        if dense_lock["model_sha256"] != sha256_file(SEG / "model.pt"):
            raise ValueError("Dense decoder lock mismatch")
        self.decoder.load_state_dict(torch.load(SEG / "model.pt", weights_only=True, map_location=self.device)["model"])
        self.mask_threshold = .5
        if decoder != "original":
            arm = decoder.removeprefix("boundary-").removesuffix("-fixed")
            self.decoder.output, fitted_threshold = adapted_head(arm, self.device)
            if not decoder.endswith("-fixed"):
                self.mask_threshold = fitted_threshold
        self.heads = {}
        for policy in ("coverage", "refreshed", "full"):
            folder = (EXTERNAL / "mask7_clam_refreshed_s42" if policy == "refreshed" else OUTPUT / f"clam_{policy}_s42")
            head = model_for("clam").to(self.device).eval()
            state = torch.load(folder / "final.pt", weights_only=True, map_location=self.device)
            complete = json.loads((folder / "complete.json").read_text())
            if sha256_file(folder / "final.pt") != complete.get("sha256", complete.get("checkpoint_sha256")):
                raise ValueError("Slide head lock mismatch")
            head.load_state_dict(state["model"])
            self.heads[policy] = head

    def mask_logits(self, levels):
        features = [level.half().float() for level in levels]
        if self.decoder_name == "original" or torch.are_deterministic_algorithms_enabled():
            return self.decoder(features, (64, 64))
        # Adaptation used PyTorch's deterministic BF16 bilinear interpolation.
        # Its rounding can change a foreground bit near the fitted threshold.
        previous = torch.get_deterministic_debug_mode()
        try:
            torch.use_deterministic_algorithms(True)
            return self.decoder(features, (64, 64))
        finally:
            torch.set_deterministic_debug_mode(previous)

    @torch.inference_mode()
    def run(self, image, destination, policy, budget_percent=None):
        destination = Path(destination)
        if destination.exists():
            raise FileExistsError(destination)
        if policy not in (*SPARSE_POLICIES, "full"):
            raise ValueError("Unsupported WSI observation policy")
        budget = (100 if policy == "full" else 10) if budget_percent is None else budget_percent
        if (policy == "full" and budget != 100) or (policy != "full" and budget not in (1, 5, 10)):
            raise ValueError("Use 100% for full scan, or 1%, 5% or 10% for a sparse policy")
        if policy in ("first_lesion", "diverse", "coarse") and self.coarse is None:
            self.coarse = coarse_model(self.device)
        if policy == "first_lesion" and self.discovery is None:
            self.discovery = load_discovery()["first_lesion"]
        destination.parent.mkdir(parents=True, exist_ok=True)
        torch.cuda.synchronize(self.device)
        start = time.perf_counter()
        meta, arrays, _ = build_tissue_grid(image)
        reader = SlideReader(image, meta, arrays, self.encoder, self.device)
        grid = arrays["high_grid_rc"]
        high_batches, masks, local_scores, detection_scores = [], [], [], []
        try:
            round_sizes(len(grid), budget)
            low = normalize(reader.encode("low", np.arange(meta["low_tiles"])), "low", self.stats)

            def reveal(indices):
                values = []
                for begin in range(0, len(indices), 64):
                    ids = indices[begin:begin + 64]
                    images = torch.stack(list(reader.pool.map(lambda i: reader.tile("high", i), ids))).to(self.device)
                    with torch.autocast("cuda", dtype=torch.bfloat16):
                        levels = pyramid(self.encoder, images)
                        embedding = self.encoder.avgpool(levels[-1].flatten(2)).flatten(1).half()
                        mask_logits = self.mask_logits(levels)
                    high = normalize(embedding, "high", self.stats)
                    original = self.teacher(high)
                    values.append(original.clamp(-18, 18))
                    ranked = self.ranker(high) if self.detector_name == "hard" else original
                    detection_scores.append(ranked.cpu().numpy())
                    high_batches.append(high)
                    tumor = F.avg_pool2d(mask_logits.float().sigmoid(), 4)[:, 0] >= self.mask_threshold
                    masks.append(np.packbits(tumor.flatten(1).cpu().numpy(), axis=1))
                scores = torch.cat(values)
                local_scores.append(scores)
                return scores

            parents = torch.as_tensor(arrays["parent_indices"], device=self.device)
            if policy in ("first_lesion", "diverse"):
                ctx = SearchContext(self.field, self.coarse, low, parents, grid)
                ids, _, _ = ctx.observe(budget, policy, reveal, self.discovery if policy == "first_lesion" else None)
            elif policy in ("refreshed", "coarse"):
                field, mode = (self.field, "refreshed") if policy == "refreshed" else (self.coarse, "static")
                ids, _, _ = observe(field, low, parents, grid, reveal, budget, mode)
            else:
                ids = np.arange(len(grid)) if policy == "full" else coverage_order(grid)[:len(grid) * budget // 100]
                reveal(ids)
            head_policy = policy if policy in self.heads else "refreshed"
            with torch.autocast("cuda", dtype=torch.bfloat16):
                logit = float(forward(self.heads[head_policy], "clam", low, torch.cat(high_batches))[0])
            top3 = float(torch.cat(local_scores).topk(min(3, len(ids))).values.mean())
            ranked = np.concatenate(detection_scores)
            peaks = peak_indices(grid, ids, ranked)
            peak_ids = ids[peaks]
            centers = arrays["high_xy_level0"][peak_ids] + 64. / np.array([meta["mpp_x"], meta["mpp_y"]])
            detector_top3 = float(np.sort(ranked.clip(-18, 18))[-3:].mean())
        finally:
            reader.close()
        # Each dense 16x16 foreground map corresponds to one acquired index. Other tissue is unobserved.
        with tempfile.NamedTemporaryFile(dir=destination.parent, suffix=".part", delete=False) as out:
            tmp = Path(out.name)
            try:
                np.savez_compressed(out, high_grid_rc=grid, acquired=ids, tumor_8um_packed=np.concatenate(masks),
                    detection_indices=peak_ids, detection_scores=ranked[peaks], detection_xy_level0=centers,
                    acquired_detector_scores=ranked, detector_top3_logit=detector_top3,
                    logit=logit, top3_logit=top3, metadata=json.dumps({"policy": policy, "head_seed": 42,
                    "head_policy": head_policy, "budget_percent": budget, "detector": self.detector_name,
                    "decoder": self.decoder_name, "mask_threshold": self.mask_threshold,
                    "detection_coordinates": "level-0 (x,y) tile centers", "nms_radius_um": 256,
                    "slide": Path(image).name, "width_um": meta["width_um"], "height_um": meta["height_um"],
                    "low_tiles": len(low), "tile_um": 128, "mask_mpp": 8, "mask_shape": [16,16],
                    "bitorder": "big", "unobserved": "any candidate index absent from acquired"}))
            except BaseException:
                tmp.unlink(missing_ok=True)
                raise
        # An exclusive link preserves an existing result even if two processes target the same output.
        try:
            os.link(tmp, destination)
        finally:
            tmp.unlink(missing_ok=True)
        torch.cuda.synchronize(self.device)
        return {"policy": policy, "seconds": time.perf_counter() - start, "logit": logit,
                "top3_logit": top3, "detector_top3_logit": detector_top3, "detections": len(peaks),
                "budget_percent": budget, "n": len(grid), "high_tiles": len(ids), "low_tiles": len(low)}


def benchmark(system):
    out = EXTERNAL / "joint_timing"
    out.mkdir(exist_ok=True)
    if (out / "paired.csv").exists():
        raise FileExistsError("Integrated timing already completed")
    design = json.loads((OUTPUT / "design.json").read_text())
    frame = manifest("dev54").set_index("slide_id")
    selections = torch.load(OUTPUT / "mask7_selections.pt", map_location="cpu", weights_only=True)
    rng = np.random.default_rng(20261119)
    with torch.inference_mode(), torch.autocast("cuda", dtype=torch.bfloat16):
        system.encoder(torch.zeros(8, 3, 224, 224, device=system.device))
    records = []
    for sid in design["timing"]:
        by_policy = {}
        for order, policy in enumerate(rng.permutation(["coverage", "refreshed", "full"]), start=1):
            path = out / f"{sid}_{policy}.npz"
            journal = path.with_suffix(".json")
            if journal.exists() and path.exists():
                record = json.loads(journal.read_text())
            else:
                record = system.run(frame.loc[sid, "image_path"], path, policy)
                record.update({"slide_id": sid, "order": order})
                atomic_json(journal, record)
            with np.load(path, allow_pickle=False) as result:
                ids = result["acquired"]
                expected = np.arange(record["n"]) if policy == "full" else selections[sid][policy + "_10"]["indices"].numpy()
                if len(np.unique(ids)) != len(expected):
                    raise ValueError("Deployed joint model exceeded budget")
                record["selection_overlap"] = len(np.intersect1d(ids, expected)) / len(ids)
                by_policy[policy] = (ids, result["tumor_8um_packed"])
            records.append(record)
            print(f"{sid}/{policy} {record['seconds']:.2f}s", flush=True)
        for record in records[-3:]:
            ids, sparse = by_policy[record["policy"]]
            full = by_policy["full"][1][ids]
            record["pixel_replay_agreement"] = float(1 - np.unpackbits(sparse ^ full, axis=1).mean())
    pd.DataFrame(records).to_csv(out / "paired.csv", index=False)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--image")
    parser.add_argument("--output")
    parser.add_argument("--policy", choices=(*SPARSE_POLICIES, "full"), default="refreshed")
    parser.add_argument("--budget-percent", type=int, choices=(1, 5, 10, 100))
    parser.add_argument("--detector", choices=("hard", "original"), default="hard")
    parser.add_argument("--decoder", choices=DECODERS, default="original")
    parser.add_argument("--benchmark", action="store_true")
    parser.add_argument("--device", default="cuda:0")
    args = parser.parse_args()
    if not args.benchmark and (not args.image or not args.output):
        parser.error("--image and --output are required for joint inference")
    if args.benchmark and (args.budget_percent is not None or args.decoder != "original"):
        parser.error("The archived benchmark specifies its own budgets and original decoder")
    system = JointInference(args.device, args.detector, args.decoder)
    if args.benchmark:
        benchmark(system)
    else:
        print(json.dumps(system.run(args.image, args.output, args.policy, args.budget_percent), indent=2))
