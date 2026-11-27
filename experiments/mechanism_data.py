"""Paired observations and whole-parent blocking for mechanism experiments."""

import hashlib
import math

import numpy as np
import torch


def select(slide, protocol, observation_seed, epoch, phase, budget=.2, target_count=512):
    if protocol not in ("scattered", "parent_blocked") or not 0 <= budget < 1:
        raise ValueError("Invalid mechanism observation protocol/budget")
    key = f"{slide['slide_id']}:{observation_seed}:{epoch}:{phase}".encode()
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key).digest()[:8], "little"))
    parents = slide["parent_indices"].numpy()
    count, limit = len(parents), math.floor(budget * len(parents))
    if protocol == "scattered":
        permutation = rng.permutation(count)
        observed, hidden = permutation[:limit], permutation[limit:]
    else:
        unique, sizes = np.unique(parents, return_counts=True)
        selected, used = [], 0
        for index in rng.permutation(len(unique)):
            if used + sizes[index] > limit:
                break
            selected.append(unique[index])
            used += int(sizes[index])
        seen = np.isin(parents, selected)
        observed = np.flatnonzero(seen)
        hidden = rng.permutation(np.flatnonzero(~seen))
    query = hidden[:target_count]
    if not len(query):
        raise ValueError("Mechanism experiment requires hidden queries")
    counts = np.bincount(parents[observed], minlength=int(parents.max()) + 1)
    siblings = counts[parents[query]]
    assert len(observed) <= limit
    assert not np.intersect1d(observed, query).size
    if protocol == "parent_blocked":
        assert not siblings.any()
    audit = {"total_candidates": count, "budget_limit": limit, "observed_count": len(observed),
             "unused_budget": limit - len(observed), "query_count": len(query),
             "zero_sibling_queries": int((siblings == 0).sum()),
             "one_plus_sibling_queries": int((siblings > 0).sum()),
             "observed_indices_sha256": hashlib.sha256(observed.tobytes()).hexdigest(),
             "query_indices_sha256": hashlib.sha256(query.tobytes()).hexdigest()}
    return observed, query, siblings, audit


def make_prediction_batch(slide, selection, stats, device):
    observed, query, siblings, audit = selection
    oi, qi = torch.from_numpy(observed), torch.from_numpy(query)
    parent_index = slide["parent_indices"]
    low = (slide["low_features"].float().to(device) - stats["low_mean"]) / stats["low_std"]
    high = (slide["high_features"][oi].float().to(device) - stats["high_mean"]) / stats["high_std"]
    target = (slide["high_features"][qi].float().to(device) - stats["high_mean"]) / stats["high_std"]
    op, qp = parent_index[oi].to(device), parent_index[qi].to(device)
    sums = high.new_zeros((len(low), high.shape[-1]))
    sums.index_add_(0, op, high)
    counts = torch.bincount(op, minlength=len(low))
    means = sums / counts.clamp_min(1)[:, None]
    batch = {"low": low[None], "observed": high[None],
             "low_coordinates": slide["low_coordinates"].to(device)[None],
             "observed_coordinates": slide["high_coordinates"][oi].to(device)[None],
             "query_coordinates": slide["high_coordinates"][qi].to(device)[None],
             "query_parents": qp[None], "parent_low": low[qp][None],
             "sibling_mean": means[qp][None], "sibling_count": counts[qp][None]}
    # Query HIGH targets are returned separately; the forward input contains only actual observations.
    return batch, target[None].detach(), torch.from_numpy(siblings), audit
