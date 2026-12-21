"""Run from project root with python -m scripts.mine_hard_samples."""
import argparse
import csv
import json
from collections import Counter
from pathlib import Path

import numpy as np
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import confusion_matrix, f1_score

PAIRS = {"glacier": "mountain", "mountain": "glacier",
         "street": "buildings", "buildings": "street"}


def splits(ids, val, targets, seed):
    ids, val = np.asarray(ids), np.asarray(val)
    if not np.array_equal(np.sort(np.r_[ids, val]), np.arange(len(targets))):
        raise ValueError("Invalid training/validation partition")
    y = np.asarray(targets)[ids]
    if min(Counter(y).values()) < 3:
        raise ValueError("Need three examples per class")
    folds = []
    for a, b in StratifiedKFold(3, shuffle=True, random_state=seed).split(ids, y):
        if np.intersect1d(ids[a], ids[b]).size:
            raise ValueError("Overlapping folds")
        folds.append((ids[a], ids[b]))
    if not np.array_equal(np.sort(np.concatenate([b for _, b in folds])), np.sort(ids)):
        raise ValueError("OOF coverage failure")
    return folds


def reason(true, first, second, margin):
    if true not in PAIRS:
        return ""
    if first == PAIRS[true]:
        return "pair_error"
    if first == true and second == PAIRS[true] and margin <= 0.15:
        return "small_margin"
    return ""


def save_csv(path, rows):
    with path.open("x", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def reviewed(folder, paths, factor):
    with (folder / "oof.csv").open(encoding="utf-8-sig") as f:
        records = list(csv.DictReader(f))
    if Counter(r["path"] for r in records) != Counter(paths):
        raise ValueError("Training samples changed")
    candidates = {r["path"]: r["true"] for r in records if r["reason"]}
    approved, seen = set(), set()
    with (folder / "review.csv").open(encoding="utf-8-sig") as f:
        for row in csv.DictReader(f):
            p = row["path"]
            if p in seen or p not in candidates or candidates[p] != row["true"]:
                raise ValueError("Invalid review row: " + p)
            seen.add(p)
            decision = row["decision"].strip().lower()
            if decision == "approve":
                approved.add(p)
            elif decision not in ("", "skip"):
                raise ValueError("Use approve, skip or blank")
    if not approved:
        raise ValueError("No approved examples")
    return [factor if p in approved else 1 for p in paths]


def main():
    import torch
    from torch import nn
    from torch.utils.data import DataLoader, Subset, WeightedRandomSampler
    from torchvision import datasets, transforms, models
    import config
    from src.datasets.dataset import create_dataloader
    from src.engine.trainer import train_one_epoch

    parser = argparse.ArgumentParser()
    parser.add_argument("action", choices=["check", "mine", "train"])
    parser.add_argument("--run", default="oof01")
    parser.add_argument("--weight", type=int, choices=[1, 2, 3], default=2)
    args = parser.parse_args()
    if not args.run.isidentifier():
        parser.error("Use a simple run name like oof02")
    folder = Path("outputs/hard_examples") / args.run
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train, val = create_dataloader()
    ids = np.asarray(train.dataset.indices, dtype=np.int64)
    valid = np.asarray(val.dataset.indices, dtype=np.int64)
    root = Path(config.TRAIN_DIR)
    data = datasets.ImageFolder(str(root), transform=transforms.Compose([
        transforms.Resize((224, 224)), transforms.ToTensor(),
        transforms.Normalize([.485, .456, .406], [.229, .224, .225])]))
    for loader in (train, val):
        if loader.dataset.dataset.samples != data.samples:
            raise ValueError("ImageFolder order differs from the project split")
    names = data.classes
    if names != ["buildings", "forest", "glacier", "mountain", "sea", "street"]:
        raise ValueError(names)
    paths = [Path(p).relative_to(root).as_posix() for p, _ in data.samples]
    seed = config.RANDOM_SEED
    folds = splits(ids, valid, data.targets, seed)
    manifest = dict(seed=seed, classes=names, train=[paths[i] for i in ids],
                    validation=[paths[i] for i in valid])
    for k, (a, b) in enumerate(folds, 1):
        print("Fold", k, "train", len(a), "holdout", len(b), "overlap 0")
        for part in (a, b):
            print(dict(Counter(names[data.targets[i]] for i in part)))
    print("OOF coverage", len(ids), "validation excluded", len(valid), device)
    if args.action == "check":
        return

    def loader(indices, training=False, weights=None):
        sampler = None
        if weights is not None:
            sampler = WeightedRandomSampler(weights, len(indices), replacement=True)
        return DataLoader(Subset(data, indices.tolist()), batch_size=32,
                          shuffle=training and sampler is None, sampler=sampler)

    def fit(indices, epochs, weights=None):
        torch.manual_seed(seed)
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = nn.Linear(model.fc.in_features, len(names))
        model.to(device)
        opt = torch.optim.Adam(model.parameters(), lr=1e-4)
        loss = nn.CrossEntropyLoss(label_smoothing=0.1)
        batches = loader(indices, True, weights)
        for epoch in range(1, epochs + 1):
            tr_loss, tr_acc = train_one_epoch(model, batches, loss, opt, device)
            print("Epoch", epoch, tr_loss, tr_acc, flush=True)
            yield model, epoch, tr_loss, tr_acc

    def predict(model, indices):
        model.eval()
        result = []
        with torch.no_grad():
            for x, _ in loader(indices):
                result.append(model(x.to(device)).log_softmax(1).cpu())
        return torch.cat(result)

    split_file = folder / "split.json"
    if args.action == "mine":
        folder.mkdir(parents=True, exist_ok=False)
        split_file.write_text(json.dumps(manifest), encoding="utf-8")
        rows = []
        for k, (a, b) in enumerate(folds, 1):
            print("Training fold", k)
            for model, *_ in fit(a, 3):
                pass
            scores = predict(model, b)
            del model
            probs, ranks = scores.exp().topk(2, dim=1)
            for i, idx in enumerate(b):
                y = data.targets[idx]
                first, second = [names[j] for j in ranks[i].tolist()]
                p, q = probs[i].tolist()
                rows.append(dict(path=paths[idx], fold=k, true=names[y],
                                 top1=first, top2=second, confidence=p, second_prob=q,
                                 true_prob=scores[i, y].exp().item(), margin=p-q,
                                 nll=-scores[i, y].item(),
                                 reason=reason(names[y], first, second, p-q)))
        save_csv(folder / "oof.csv", rows)
        queue = [dict(**r, decision="") for r in rows if r["reason"]]
        if queue:
            save_csv(folder / "review.csv", sorted(queue, key=lambda r: -r["nll"]))
        print("Candidates", len(queue), folder)
        return

    if json.loads(split_file.read_text(encoding="utf-8")) != manifest:
        raise ValueError("Split changed. Mine a new run.")
    weights = reviewed(folder, manifest["train"], args.weight)
    out = folder / ("weight_" + str(args.weight))
    out.mkdir(exist_ok=False)
    save_csv(out / "sampling.csv", [dict(path=p, weight=w)
                                    for p, w in zip(manifest["train"], weights)])
    history = []
    best = -1
    y = np.asarray(data.targets)[valid]
    for model, epoch, loss, acc in fit(ids, 10, weights):
        logits = predict(model, valid)
        pred = logits.argmax(1).numpy()
        cm = confusion_matrix(y, pred, labels=range(len(names)))
        row = dict(epoch=epoch, train_loss=loss, train_acc=acc,
                   val_acc=float((pred == y).mean()),
                   macro_f1=float(f1_score(y, pred, average="macro")),
                   val_nll=float(-logits[torch.arange(len(y)), torch.tensor(y)].mean()))
        for src, dst in PAIRS.items():
            row[src + "_to_" + dst] = int(cm[names.index(src), names.index(dst)])
        history.append(row)
        print(row)
        if row["val_acc"] > best:
            best = row["val_acc"]
            torch.save(model.state_dict(), out / "best.pth")
            (out / "best.json").write_text(json.dumps(row, indent=2), encoding="utf-8")
    save_csv(out / "history.csv", history)


if __name__ == "__main__":
    main()
