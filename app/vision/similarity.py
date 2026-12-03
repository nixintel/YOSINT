"""Group crops that look alike, using YOLO classification-backbone embeddings.

Raw embeddings from the backbone are all very similar to each other (cosine ~0.85 even for
unrelated crops), so before comparing we subtract the mean embedding of the job and re-normalise.
That spreads similarities over [-1, 1] so a threshold like 0.55 is meaningful.
"""

from __future__ import annotations

import numpy as np


def embed_images(images: list[np.ndarray], weights: str, device: str, batch: int = 32) -> np.ndarray:
    from ultralytics import YOLO

    model = YOLO(weights)
    out = []
    for i in range(0, len(images), batch):
        chunk = images[i:i + batch]
        for t in model.embed(chunk, device=device, verbose=False):
            out.append(t.detach().float().cpu().numpy().ravel())
    if not out:
        return np.zeros((0, 0), dtype=np.float32)
    return np.stack(out).astype(np.float32)


def l2norm(x: np.ndarray) -> np.ndarray:
    n = np.linalg.norm(x, axis=1, keepdims=True)
    return x / np.maximum(n, 1e-12)


def center(x: np.ndarray) -> np.ndarray:
    return l2norm(x - x.mean(axis=0, keepdims=True)) if len(x) > 1 else l2norm(x)


def group(emb: np.ndarray, labels: list[str], threshold: float, order: list[int] | None = None) -> list[int]:
    """Greedy centroid clustering within each label (class).

    Crops are visited in `order` (e.g. highest confidence first); each joins the most similar existing
    group of the same class if cosine(crop, group centroid) >= threshold, otherwise starts a new group.
    Returns a group index per crop (groups are numbered 0..G-1, largest first).
    """
    n = len(labels)
    if n == 0:
        return []
    x = center(emb)
    order = order if order is not None else list(range(n))
    assign = [-1] * n
    groups: list[dict] = []  # {label, sum, members}
    for i in order:
        best, best_sim = None, threshold
        for gi, g in enumerate(groups):
            if g["label"] != labels[i]:
                continue
            c = g["sum"] / np.linalg.norm(g["sum"])
            sim = float(x[i] @ c)
            if sim >= best_sim:
                best, best_sim = gi, sim
        if best is None:
            groups.append({"label": labels[i], "sum": x[i].copy(), "members": [i]})
            best = len(groups) - 1
        else:
            groups[best]["sum"] += x[i]
            groups[best]["members"].append(i)
        assign[i] = best
    # renumber: largest groups first
    ranking = sorted(range(len(groups)), key=lambda g: -len(groups[g]["members"]))
    remap = {old: new for new, old in enumerate(ranking)}
    return [remap[a] for a in assign]
