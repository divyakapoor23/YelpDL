"""Run all ablations on exactly the same examples."""

import argparse
import json
from pathlib import Path

import pandas as pd
import torch
from torch.nn import functional as F
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.linear_model import LogisticRegression
from sklearn.pipeline import make_pipeline

from data import ROOT, features, prepare
from models import MODES, classifier, encode, encoder, vocabulary
from evaluation import metrics, predict


def mappings(frame):
    def ids(values):
        return {v: i for i, v in enumerate(values, 1)}

    return dict(
        vocab=vocabulary(frame.text),
        regions=ids(sorted(frame.region.unique())),
        categories=ids(frame.cuisine.value_counts().head(20).index),
    )


def tensors(frame, visual, maps):
    return (
        visual,
        torch.tensor([encode(s, maps["vocab"]) for s in frame.text]),
        torch.tensor([maps["regions"].get(s, 0) for s in frame.region]),
        torch.tensor(frame.target.values, dtype=torch.float32),
        torch.tensor([maps["categories"].get(s, 0) for s in frame.cuisine]),
        torch.tensor((frame.stars.values - 1) / 4, dtype=torch.float32),
    )


def fit(mode, seed, train, val, maps, args, file):
    torch.manual_seed(seed)
    model = classifier(mode, maps)
    optimizer = torch.optim.Adam(model.parameters(), lr=args.lr)
    history, best, chosen = [], -1, 0
    for epoch in range(1, args.epochs + 1):
        model.train()
        for index in torch.randperm(len(train[0])).split(args.batch):
            img, words, region, y, category, stars = (t[index] for t in train)
            out = model(img, words, region)
            loss = F.binary_cross_entropy_with_logits(out["sentiment"], y)
            if "category" in out:
                loss += 0.5 * F.cross_entropy(out["category"], category)
                loss += 0.3 * F.mse_loss(out["rating"], stars)
            optimizer.zero_grad()
            loss.backward()
            optimizer.step()
        scores = metrics(val[3].numpy(), predict(model, val, args.batch)[0])
        history.append(scores)
        if scores["f1"] > best:
            best, chosen = scores["f1"], epoch
            torch.save(model.state_dict(), file)
        if epoch - chosen >= 3:
            break
    print(seed, mode, "best validation", chosen, best, flush=True)
    return dict(epoch=chosen, validation=history)


def save_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, default=str) + "\n")


def run(args):
    folder = args.folder
    folder.mkdir(parents=True, exist_ok=False)
    save_json(folder / "settings.json", vars(args))
    prepare(folder, args.split_seed, args.size, args.cap, args.review_limit)
    experiment(args)


def experiment(args):
    folder = args.folder
    train = pd.read_pickle(folder / "train.pkl")
    val = pd.read_pickle(folder / "validation.pkl")
    maps = mappings(train)
    x = tensors(train, torch.load(folder / "train.pt", weights_only=True), maps)
    v = tensors(val, torch.load(folder / "validation.pt", weights_only=True), maps)
    baseline = make_pipeline(
        TfidfVectorizer(ngram_range=(1, 2), max_features=50000, sublinear_tf=True),
        LogisticRegression(max_iter=500),
    )
    baseline.fit(train.text, train.target)
    weights = pd.Series(baseline[1].coef_[0], index=baseline[0].get_feature_names_out())
    weights.to_csv(folder / "text_tfidf_term_scores.csv")
    save_json(
        folder / "protocol.json",
        dict(
            backend="mps" if torch.backends.mps.is_available() else "cpu",
            encoder="ResNet18 ImageNet V1 frozen",
            max_length=150,
            max_vocab=20000,
            optimizer="Adam",
            patience=3,
            category_weight=0.5,
            rating_weight=0.3,
            tfidf=baseline[0].get_params(),
            logistic=baseline[1].get_params(),
            selection="validation positive F1",
            threshold=0.5,
            deployment_seed=args.seeds[0],
            deployment_mode=MODES[3],
        ),
    )
    records = {}
    for seed in args.seeds:
        for i, mode in enumerate(MODES):
            file = folder / f"{seed}-{i}.pt"
            record = dict(
                settings=vars(args),
                seed=seed,
                mode=mode,
                **fit(mode, seed, x, v, maps, args, file),
            )
            records[file] = record
            save_json(file.with_suffix(".json"), record)

    # Predesignated deployment model and seed. No test-driven selection.
    state = torch.load(folder / f"{args.seeds[0]}-3.pt", weights_only=True)
    torch.save(
        dict(model=state, maps=maps, encoder=encoder().state_dict()), folder / "app.pt"
    )
    from evaluation import report

    test = pd.read_pickle(folder / "test.pkl")
    held = tensors(test, features(test), maps)
    scores = {}
    attention = {}
    for file, record in records.items():
        model = classifier(record["mode"], maps)
        model.load_state_dict(torch.load(file, weights_only=True))
        probs, peaks = predict(model, held, args.batch)
        record["test"] = metrics(test.target, probs)
        save_json(file.with_suffix(".json"), record)
        scores.setdefault(record["mode"], []).append(probs)
        if peaks is not None:
            attention.setdefault(record["mode"], []).append(peaks)
    scores["Majority"] = [[int(train.target.mean() >= 0.5)] * len(test)]
    scores["TF-IDF + logistic"] = [baseline.predict_proba(test.text)[:, 1]]
    report(test, held[0].numpy(), scores, attention, args)
    print("Results saved in", folder / "summary")


def options():
    parser = argparse.ArgumentParser()
    parser.add_argument("--folder", type=Path, default=ROOT / "runs/main")
    parser.add_argument("--size", type=int, default=30000)
    parser.add_argument("--cap", type=int, default=5)
    parser.add_argument("--review-limit", type=int)
    parser.add_argument("--split-seed", type=int, default=42)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 43, 44])
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch", type=int, default=256)
    parser.add_argument("--lr", type=float, default=0.003)
    parser.add_argument("--confidence", type=float, default=0.8)
    args = parser.parse_args()
    if len(set(args.seeds)) != len(args.seeds) or not 0.5 < args.confidence < 1:
        parser.error("Use unique seeds and confidence between .5 and 1.")
    return args


if __name__ == "__main__":
    torch.set_num_threads(4)
    run(options())
