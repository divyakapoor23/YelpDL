"""Validation scoring and a single final evaluation of all locked runs."""

import numpy as np
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
import torch


def metrics(y, probabilities):
    pred = np.asarray(probabilities) >= 0.5
    return dict(
        accuracy=accuracy_score(y, pred),
        precision=precision_score(y, pred, zero_division=0),
        recall=recall_score(y, pred, zero_division=0),
        f1=f1_score(y, pred, zero_division=0),
        macro_f1=f1_score(y, pred, average="macro", zero_division=0),
    )


@torch.inference_mode()
def predict(model, tensors, batch):
    model.eval()
    probs, peaks = [], []
    for start in range(0, len(tensors[0]), batch):
        out = model(*(t[start : start + batch] for t in tensors[:3]))
        probs.append(out["sentiment"].sigmoid())
        if "attention" in out:
            peaks.append(out["attention"].amax(1))
    return torch.cat(probs).numpy(), torch.cat(peaks).numpy() if peaks else None


def gap_table(test, scores, threshold):
    from models import MODES

    frame = test.copy()
    keep = np.ones(len(frame), dtype=bool)
    for col, mode in zip(("image_prob", "text_prob"), MODES[:2]):
        p = np.mean(scores[mode], axis=0)
        frame[col] = p
        keep &= np.maximum(p, 1 - p) >= threshold
    frame["eligible"] = keep
    frame["mismatch"] = (frame.image_prob >= 0.5) != (frame.text_prob >= 0.5)
    return frame


def groups(frame, column):
    total = frame.groupby(column).size().rename("pairs")
    selected = frame[frame.eligible].groupby(column).mismatch
    summary = total.to_frame().join(
        selected.agg(eligible="size", mismatches="sum", rate="mean")
    )
    summary[["eligible", "mismatches"]] = (
        summary[["eligible", "mismatches"]].fillna(0).astype(int)
    )
    return summary.sort_values("eligible", ascending=False).reset_index()


def report(test, features, scores, attention, args):
    import pandas as pd

    out = args.folder / "summary"
    out.mkdir()
    rows = []
    for mode, runs in scores.items():
        results = pd.DataFrame([metrics(test.target, p) for p in runs])
        row = dict(
            model=mode,
            runs=len(runs),
            pairs=len(test),
            restaurants=test.business_id.nunique(),
        )
        row.update(results.mean())
        row.update(results.std().add_suffix("_sd"))
        rows.append(row)
    summary = pd.DataFrame(rows)
    summary.to_csv(out / "ablation_results.csv", index=False)
    print(summary.to_string(index=False), flush=True)
    (args.folder / "metrics.json").write_text(
        summary.to_json(orient="records", indent=2)
    )
    peaks = pd.DataFrame(
        [
            dict(
                model=k,
                mean_peak=np.mean(v),
                seed_sd=np.std(np.mean(v, axis=1), ddof=1) if len(v) > 1 else None,
            )
            for k, v in attention.items()
        ]
    )
    peaks.to_csv(out / "attention.csv", index=False)

    frame = gap_table(test, scores, args.confidence)
    for model, probs in scores.items():
        frame[model] = np.mean(probs, axis=0)
    frame.to_csv(args.folder / "predictions.csv", index=False)
    cases = frame[frame.eligible & frame.mismatch]
    audit = cases.sample(min(50, len(cases)), random_state=args.split_seed).copy()
    audit["manual_notes"] = ""
    audit.to_csv(args.folder / "audit.csv", index=False)
    pd.DataFrame(
        [
            dict(
                threshold=args.confidence,
                pairs=len(frame),
                eligible=frame.eligible.sum(),
                mismatches=len(cases),
                sampled=len(audit),
                image_positive=int((cases.image_prob >= 0.5).sum()),
                text_correct=int(((cases.text_prob >= 0.5) == cases.target).sum()),
            )
        ]
    ).to_csv(out / "gap.csv", index=False)
    print("Eligible", frame.eligible.sum(), "disagreements", len(cases), flush=True)
    for col in ("region", "cuisine"):
        groups(frame, col).to_csv(out / f"gap_{col}.csv", index=False)
    cells = frame.groupby(["cuisine", "region"]).target.agg(["mean", "size"])
    spread = (
        cells[cells["size"] >= 10]
        .groupby("cuisine")["mean"]
        .agg(["min", "max", "size"])
    )
    spread = spread[spread["size"] >= 2].copy()
    spread["range"] = spread["max"] - spread["min"]
    spread.sort_values("range", ascending=False).to_csv(out / "spread.csv")
    plots(out, frame, features, summary, peaks, spread, args.split_seed)


def plots(out, frame, features, summary, peaks, spread, seed):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import pandas as pd
    from sklearn.metrics import ConfusionMatrixDisplay
    from sklearn.decomposition import PCA
    from sklearn.manifold import TSNE
    from models import MODES

    def save(name, title):
        plt.title(title)
        plt.tight_layout()
        plt.savefig(out / (name + ".png"), dpi=145, bbox_inches="tight")
        plt.close()

    def bars(series, name, title, error=None):
        fig, ax = plt.subplots(figsize=(8, 4.5))
        if len(series):
            series.plot.barh(ax=ax, color="#176e74", xerr=error)
            ax.set_xlim(0, 1)
        else:
            ax.text(0.5, 0.5, "No qualifying groups", ha="center")
        save(name, title)

    weights = pd.read_csv(out.parent / "text_tfidf_term_scores.csv", index_col=0).iloc[
        :, 0
    ]
    extremes = pd.concat([weights.nsmallest(8), weights.nlargest(8)]).sort_values()
    extremes.plot.barh(
        color=["#176e74" if value > 0 else "#ac482e" for value in extremes]
    )
    save(
        "text_tfidf_keywords",
        "Largest signed training coefficients · logistic regression",
    )

    ablations = summary.set_index("model")
    bars(
        ablations.f1,
        "final_model_f1_bar",
        "Test F1 · positive class ± seed SD",
        ablations.f1_sd.fillna(0),
    )
    bars(
        peaks.set_index("model").mean_peak,
        "final_attention_comparison",
        "Average maximum attention weight on a review token",
    )
    ConfusionMatrixDisplay.from_predictions(
        frame.target,
        frame[MODES[3]] >= 0.5,
        display_labels=["Negative", "Positive"],
        cmap="Blues",
    )
    save(
        "final_full_model_confusion_matrix",
        "Full model · mean probability across seeds",
    )
    for col in ("region", "cuisine"):
        table = groups(frame, col)
        top = table[table.eligible >= 10].head(12).set_index(col)
        bars(
            top.rate,
            "final_perception_gap_by_" + col,
            "Disagreement · groups with ≥10 confident pairs, ordered by volume",
        )
    bars(
        spread["range"].nlargest(12),
        "final_region_cuisine_spread",
        "Range of positive label shares across regions · ≥10 pairs per cell",
    )

    rng = np.random.default_rng(seed)
    idx = rng.choice(len(frame), min(len(frame), 1500), replace=False)
    sample = frame.iloc[idx][["region", "target"]].copy()
    pca = PCA(n_components=min(50, len(idx)), random_state=seed)
    reduced = pca.fit_transform(features[idx])
    plt.plot(
        np.arange(1, reduced.shape[1] + 1), np.cumsum(pca.explained_variance_ratio_)
    )
    plt.xlabel("Principal components")
    save(
        "visual_features_pca_scree",
        "Cumulative explained variance · frozen ResNet features",
    )
    sample[["x", "y"]] = TSNE(
        random_state=seed, perplexity=min(30, len(idx) - 1)
    ).fit_transform(reduced)
    sample.to_csv(out.parent / "visual_features_tsne.csv", index=False)
    sample["region"] = sample.region.where(
        sample.region.isin(sample.region.value_counts().head(6).index), "Other"
    )
    sample["sentiment"] = sample.target.map({0: "Negative", 1: "Positive"})
    for col in ("sentiment", "region"):
        for label, points in sample.groupby(col):
            plt.scatter(points.x, points.y, label=label, s=8, alpha=0.55)
        plt.legend(fontsize=7)
        save("visual_features_tsne_" + col, "Frozen image features · t-SNE by " + col)
