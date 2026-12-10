"""Sorting: the recognition errors measured on photographs, injected into simulated clearing episodes."""

from __future__ import annotations

import numpy as np

from debrisbench.materials import CLASSES


def sort_episodes(records: list[dict], y, predicted, confidence=None, threshold: float = 0.0, draws: int = 20, seed: int = 0) -> dict:
    """Sort what the episodes lifted, with a recognizer that was tested on real crops.

    `y`, `predicted` and `confidence` are the true class, the predicted class (indices into `CLASSES`, -1 for none) and the
    confidence of the recognizer on every test crop. Every successful lift is paired with a test crop drawn at random from the
    class of the grasped object, and everything lifted goes to the bin of the class that was predicted for the crop. Where the
    confidence is below `threshold` the recognizer abstains and the lift goes to a residue bin.

    Returns means over scenes and draws:
        recovery  objects in the bin of their class / all objects of the scene
        purity    objects in the bin of their class / objects in the bins of the classes
        residue   objects in the residue bin / objects lifted
    """
    rng = np.random.default_rng(seed)
    y, predicted = np.asarray(y), np.asarray(predicted)
    keep = np.ones(len(y), dtype=bool) if confidence is None else np.asarray(confidence) >= threshold
    crops = [np.flatnonzero(y == c) for c in range(len(CLASSES))]
    recovery, purity, residue, lifted = [], [], 0, 0
    for _ in range(draws):
        for r in records:
            cls = [CLASSES.index(o["cls"]) for o in r["objects"]]
            correct = binned = 0
            for a in r["attempts"]:
                if a["outcome"] != "success":
                    continue
                grasped = a["target"] if a["target"] in a["lifted"] else a["lifted"][0]
                k = int(rng.choice(crops[cls[grasped]]))
                lifted += len(a["lifted"])
                if not keep[k]:
                    residue += len(a["lifted"])
                    continue
                binned += len(a["lifted"])
                correct += sum(predicted[k] == cls[i] for i in a["lifted"])
            recovery.append(correct / len(cls))
            if binned:
                purity.append(correct / binned)
    return {"recovery": float(np.mean(recovery)), "purity": float(np.mean(purity)) if purity else float("nan"), "residue": residue / max(lifted, 1)}
