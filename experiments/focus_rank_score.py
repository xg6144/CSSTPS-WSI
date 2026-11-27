"""Evaluate sealed observations against dense and individual-focus references."""

from zipfile import ZipFile
import json

import h5py
import numpy as np
import openslide
import pandas as pd
from threadpoolctl import threadpool_limits

from pmf.encoder import sha256_file
from pmf.lesion_evaluation import froc_inputs, froc_weighted, match_lesions, patient_bootstrap, peak_indices
from pmf.lesion_search import round_sizes
from .cam17_score import evaluation_components, truth_at_tile_centers
from .cam17plus_cohort import XMLS, freeze, freeze_json, xml_polygons
from .cam17plus_score import center_labels, rasterize
from .field_failure_attribution import one_fp_threshold
from .field_segmentation_score import tile_counts, whole_truth
from .field_verifier_pilot import bootstrap_weights, development
from .focus_rank_cohort import STUDY
from .focus_rank_predict import ARMS, PREDS, verify_lock
from .replay_cam17plus_froc import weighted_sensitivity


SMALL_MM2 = .10


def reference(row, grid, meta, archive):
    if row.stage == "negative":
        return None, np.zeros(len(grid), dtype=int), [], {}
    mpp = np.array([meta["mpp_x"], meta["mpp_y"]])
    dims = (meta["width"], meta["height"])
    xy = np.floor(grid[:, ::-1].astype(float)*128./mpp) + 64./mpp
    if row.role == "external":
        truth = rasterize(xml_polygons(archive.read(row.xml_member)), dims, mpp)
        components, eligible = evaluation_components(truth, 8., 8.)
        labels = center_labels(components, xy, mpp)
        counts = np.bincount(components[truth])
        areas = {c: counts[c]*64e-6 for c in eligible}
    else:
        truth, _ = whole_truth(row, meta)
        with openslide.OpenSlide(row.mask_path) as slide:
            level = slide.get_best_level_for_downsample(8./np.sqrt(mpp.prod()))
            ds = slide.level_downsamples[level]
            size = tuple(np.ceil(np.array(dims)/ds).astype(int))
            native = np.asarray(slide.read_region((0,0), level, size))[:,:,0] == 2
        components, eligible = evaluation_components(native, *(mpp[::-1]*ds))
        counts = np.bincount(components[native])
        areas = {c: counts[c]*mpp.prod()*ds**2*1e-6 for c in eligible}
        labels, expected = truth_at_tile_centers(row)
        np.testing.assert_array_equal(eligible, expected)
        with h5py.File(row.feature_path) as h:
            np.testing.assert_array_equal(grid, h["high_grid_rc"][:])
    return truth, labels, eligible, areas


def per_slide(frame, hashes):
    samples, lesions, cases, small_cases = [], [], {}, {}
    with ZipFile(XMLS) as archive:
        for row in frame.itertuples(index=False):
            path = PREDS/(row.slide_id+".npz")
            if sha256_file(path) != hashes[row.slide_id]:
                raise ValueError(f"Changed predictions for {row.slide_id}")
            with np.load(path, allow_pickle=False) as z:
                grid, union = z["grid"], z["union"]
                meta = json.loads(z["metadata"].item())
                truth, labels, eligible, areas = reference(row, grid, meta, archive)
                total = int(truth.sum()) if truth is not None else 0
                pred, seen, tp = tile_counts(z["bits"], grid[union], truth, (meta["height_um"],meta["width_um"]))
                scores = z["scores"]
                ends = np.cumsum(round_sizes(len(grid), 10))
                for arm in ARMS:
                    ids = z[arm]
                    pos = np.searchsorted(union, ids)
                    np.testing.assert_array_equal(union[pos], ids)
                    peaks = peak_indices(grid, ids, scores[pos])
                    case = match_lesions(scores[pos][peaks], labels[ids[peaks]], eligible)
                    cases[row.slide_id,arm] = case
                    first, small_reached, small_n, small_scores = [], 0, 0, []
                    for focus, hit in zip(eligible, case["tp"]):
                        reads = np.flatnonzero(labels[ids] == focus)
                        index = int(reads[0]+1) if len(reads) else 0
                        first.append(index)
                        small = bool(areas[focus] <= SMALL_MM2)
                        if small:
                            small_reached += bool(index)
                            small_n += 1
                            small_scores.append(hit)
                        lesions.append(dict(role=row.role, center=row.center, slide_id=row.slide_id, component=focus,
                            arm=arm, area_mm2=areas[focus], small=small, reached=bool(index), observed_centers=len(reads),
                            first_read=index, first_round=int(np.searchsorted(ends, index)+1) if index else 0, peak=hit))
                    small_cases[row.slide_id,arm] = dict(tp=small_scores, fp=case["fp"], lesions=small_n)
                    true_positive, foreground = int(tp[pos].sum()), int(pred[pos].sum())
                    samples.append(dict(role=row.role, slide_id=row.slide_id, center=row.center, stage=row.stage,
                        arm=arm, candidates=len(grid), reads=len(ids), lesions=len(eligible), reached=sum(i>0 for i in first),
                        small_lesions=small_n, small_reached=small_reached, gt_pixels=total,
                        seen_pixels=int(seen[pos].sum()), tp_pixels=true_positive, foreground_pixels=foreground,
                        dice=2*true_positive/(foreground+total) if total else np.nan, fp_mm2=(foreground-true_positive)*64e-6,
                        top3=float(np.sort(scores[pos])[-3:].mean())))
    return pd.DataFrame(samples), pd.DataFrame(lesions), cases, small_cases


def ratio(num, den):
    return np.divide(num, den, out=np.full(np.shape(num),np.nan,dtype=float), where=den>0)


def contrasts():
    pairs = [(p+"_focus", p+"_direct") for p in ("original","enriched")]
    pairs += [(p+"_focus_pmf",p+"_focus") for p in ("original","enriched")]
    pairs += [(p+"_focus_pmf",p+"_direct") for p in ("original","enriched")]
    pairs += [("enriched_"+k, "original_"+k) for k in ("direct","focus","focus_pmf")]
    return pairs


def aggregate(frame, samples, lesions, cases, small_cases):
    rows, differences, pair_counts, curves = [], [], [], []
    for role, group in frame.groupby("role"):
        group = group.reset_index(drop=True)
        if role == "external":
            if not group.challenge_group.is_unique:
                raise ValueError("Expected one WSI per released group")
            draws = patient_bootstrap(group.challenge_group, group.center, repetitions=10000, seed=20261124)
            w = np.vstack([np.ones(len(group)), draws])
        else:
            w = bootstrap_weights(group)
        positive = group.stage.eq("micro").to_numpy()
        part = samples[samples.role.eq(role)]
        values = {}
        for arm in ARMS:
            records = [cases[sid,arm] for sid in group.slide_id]
            subgroups = [small_cases[sid,arm] for sid in group.slide_id]
            d = part[part.arm.eq(arm)].set_index("slide_id").loc[group.slide_id]
            curve = weighted_sensitivity(records, w)
            small_curve = weighted_sensitivity(subgroups, w)
            np.testing.assert_allclose(curve[0], froc_weighted(froc_inputs(records), w[:1])[0], atol=1e-7)
            mask = lesions.role.eq(role) & lesions.arm.eq(arm)
            cutoff = one_fp_threshold(records)
            lesions.loc[mask, "detected_1fp"] = lesions.loc[mask, "peak"].ge(cutoff)
            selected = lesions[mask]
            np.testing.assert_allclose(selected.detected_1fp.astype(bool).mean(), curve[0,2], atol=1e-7)
            small = selected[selected.small]
            if len(small):
                np.testing.assert_allclose(small.detected_1fp.astype(bool).mean(), small_curve[0,2], atol=1e-7)
            wp, wn = w[:,positive], w[:,~positive]
            metrics = dict(froc=curve.mean(1), sensitivity_1fp=curve[:,2], small_sensitivity_1fp=small_curve[:,2],
                reach=ratio(w@d.reached.to_numpy(), w@d.lesions.to_numpy()),
                small_reach=ratio(w@d.small_reached.to_numpy(), w@d.small_lesions.to_numpy()),
                observed_tumor_fraction=ratio(w@d.seen_pixels.to_numpy(), w@d.gt_pixels.to_numpy()),
                dice=ratio(wp@d.dice.to_numpy()[positive], wp.sum(1)),
                negative_fp_mm2=ratio(wn@d.fp_mm2.to_numpy()[~positive], wn.sum(1)))
            values[arm] = metrics
            rows.append(dict(role=role, arm=arm, slides=len(group), lesions=int(d.lesions.sum()),
                reached=int(d.reached.sum()), small_lesions=int(d.small_lesions.sum()), small_reached=int(d.small_reached.sum()),
                detected_1fp=int(selected.detected_1fp.sum()), small_detected_1fp=int(small.detected_1fp.sum()),
                candidates=int(d.candidates.sum()), reads=int(d.reads.sum()), **{k:v[0] for k,v in metrics.items()}))
            curves.extend(dict(role=role,arm=arm,fp_per_slide=rate,sensitivity=val)
                          for rate,val in zip((.25,.5,1.,2.,4.,8.),curve[0]))
        for left,right in contrasts():
            for metric, a in values[left].items():
                diff = a - values[right][metric]
                lo, hi = np.nanquantile(diff[1:],[.025,.975])
                differences.append(dict(role=role,first=left,second=right,metric=metric,delta=diff[0],
                    lower95=lo,upper95=hi,valid_replicates=int(np.isfinite(diff[1:]).sum())))
            for stratum, g in (("all",lesions[lesions.role.eq(role)]), ("small",lesions[lesions.role.eq(role)&lesions.small])):
                for event in ("reached","detected_1fp"):
                    wide = g.pivot(index=["slide_id","component"], columns="arm", values=event)
                    a,b = wide[left].astype(bool),wide[right].astype(bool)
                    pair_counts.append(dict(role=role, first=left,second=right,stratum=stratum,event=event,
                        both=int((a&b).sum()), gained=int((a&~b).sum()), lost=int((~a&b).sum()), neither=int((~a&~b).sum())))
    return pd.DataFrame(rows), pd.DataFrame(differences), pd.DataFrame(pair_counts), pd.DataFrame(curves)


def main():
    lock = json.loads((STUDY/"prediction_lock.json").read_text())
    if lock["model"] != verify_lock(STUDY/"model_lock.json"):
        raise ValueError("Prediction and model seals differ")
    verify_lock(STUDY/"external_design.json")
    frame = pd.concat([development(),pd.read_csv(STUDY/"external_cohort.csv",keep_default_na=False)],ignore_index=True)
    if set(frame.slide_id) != set(lock["files"]):
        raise ValueError("Prediction cohort differs")
    samples, lesions, cases, small_cases = per_slide(frame, lock["files"])
    summary, paired, events, curves = aggregate(frame, samples, lesions, cases, small_cases)
    for name, table in (("summary",summary),("paired",paired),("paired_foci",events),("per_slide",samples),
                        ("per_lesion",lesions),("froc_curves",curves)):
        freeze(STUDY/(name+".csv"), table.to_csv(index=False).encode())
    freeze_json(STUDY/"evaluation.json", dict(input_sha256=sha256_file(STUDY/"prediction_lock.json"),
        images=len(frame), policy_traces=len(samples), arms=list(ARMS), small_area_mm2=SMALL_MM2,
        files={k:sha256_file(STUDY/(k+".csv")) for k in ("summary","paired","paired_foci","per_slide","per_lesion","froc_curves")}))
    print(summary[["role","arm","reached","small_reached","froc","dice","negative_fp_mm2"]].round(4).to_string(index=False))


if __name__ == "__main__":
    with threadpool_limits(limits=2):
        main()
