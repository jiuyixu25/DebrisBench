"""Train the predictor of TD-D+F on simulated grasp trials (scripts/collect_trials.py).

    python scripts/train_predictor.py --train data/trials/train/r* --val data/trials/val/r* --out outputs/predictor.pt

Keeps the epoch with the lowest validation loss. "First choice" is the share of pile states in which the candidate with the
highest predicted success, among those tried, succeeded.
"""

import argparse
from pathlib import Path

import numpy as np
import torch

from debrisbench.planners.predictor import build_net


def load(dirs: list[str]) -> dict:
    parts, states = [], 0
    for d in dirs:
        for f in sorted(Path(d).glob("*/*.npz")):
            z = np.load(f)
            n = len(z["outcome"])
            if n:
                parts.append({"crops": z["crops"], "scalars": z["scalars"], "outcome": z["outcome"], "rank": z["rank"],
                              "friction": np.full(n, z["friction"], dtype=np.float32), "state": states + z["step"]})
                states += int(z["step"].max()) + 1
    if not parts:
        raise SystemExit(f"no trials in {' '.join(dirs)}")
    return {k: np.concatenate([p[k] for p in parts]) for k in parts[0]}


def auc(score: np.ndarray, label: np.ndarray) -> float:
    ranks = np.empty(len(score))
    ranks[np.argsort(score)] = np.arange(1, len(score) + 1)
    n_pos, n_neg = label.sum(), (~label).sum()
    return float((ranks[label].sum() - n_pos * (n_pos + 1) / 2) / max(n_pos * n_neg, 1))


def first_choice(score: np.ndarray, data: dict) -> float:
    order = np.lexsort((-score, data["state"]))
    first = order[np.r_[True, np.diff(data["state"][order]) != 0]]
    return float((data["outcome"][first] == 0).mean())


def predict(net, data: dict, device: str, batch: int = 4096) -> np.ndarray:
    """Success probability of every trial under the friction of its scene."""
    net.eval()
    out = []
    with torch.no_grad():
        for i in range(0, len(data["outcome"]), batch):
            crops = torch.from_numpy(data["crops"][i:i + batch]).to(device).float()
            scalars, friction = (torch.from_numpy(data[k][i:i + batch]).to(device) for k in ("scalars", "friction"))
            logits = sum(net(torch.flip(crops, dims), scalars, friction) for dims in ([], [2], [3], [2, 3])) / 4.0
            out.append(torch.softmax(logits, dim=1)[:, 0].cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser(formatter_class=argparse.RawDescriptionHelpFormatter, description=__doc__)
    ap.add_argument("--train", nargs="+", required=True)
    ap.add_argument("--val", nargs="+", required=True)
    ap.add_argument("--out", default="outputs/predictor.pt")
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--batch", type=int, default=512)
    ap.add_argument("--lr", type=float, default=1e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()
    torch.manual_seed(args.seed)
    train, val = load(args.train), load(args.val)
    success = val["outcome"] == 0
    n = len(train["outcome"])
    print(f"{n} training trials, {100 * (train['outcome'] == 0).mean():.1f}% succeeded, {len(success)} validation trials, {100 * success.mean():.1f}% succeeded")
    print(f"first choice on the validation trials: {100 * first_choice(-val['rank'].astype(float), val):.1f}% by the hand-crafted score")

    net = build_net().to(args.device)
    optimizer = torch.optim.AdamW(net.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    schedule = torch.optim.lr_scheduler.OneCycleLR(optimizer, max_lr=args.lr, total_steps=args.epochs * int(np.ceil(n / args.batch)))
    tensors = {k: torch.from_numpy(train[k]) for k in ("crops", "scalars", "friction", "outcome")}
    best = np.inf
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    for epoch in range(args.epochs):
        net.train()
        total = 0.0
        for idx in torch.randperm(n).split(args.batch):
            crops, scalars, friction, outcome = (tensors[k][idx].to(args.device) for k in ("crops", "scalars", "friction", "outcome"))
            # The gripper is symmetric: the mirror images of a grasp are the same grasp.
            crops = torch.flip(crops.float(), [d for d in (2, 3) if torch.rand(()) < 0.5])
            loss = torch.nn.functional.cross_entropy(net(crops, scalars, friction), outcome)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
            schedule.step()
            total += loss.item() * len(idx)
        p = predict(net, val, args.device)
        val_loss = float(-np.mean(np.log(np.where(success, p, 1.0 - p) + 1e-6)))
        print(f"epoch {epoch + 1:3d}  train {total / n:.4f}  val {val_loss:.4f}  AUC {auc(p, success):.3f}  first choice {100 * first_choice(p, val):.1f}%", flush=True)
        if val_loss < best:
            best = val_loss
            torch.save({k: v.detach().cpu() for k, v in net.state_dict().items()}, args.out)
    print(f"validation loss {best:.4f} -> {args.out}")


if __name__ == "__main__":
    main()
