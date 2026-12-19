"""Streamlit results explorer and single-checkpoint inference demo."""

import hashlib
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile
from urllib.request import urlopen

import pandas as pd
from PIL import Image
import plotly.express as px
import streamlit as st

ROOT = Path(__file__).resolve().parent
SUMMARY = ROOT / "outputs" / "summary"
TABLES = ("ablation_results", "gap", "gap_region", "gap_cuisine", "attention", "spread")


def load_tables(folder=SUMMARY):
    return {name: pd.read_csv(folder / f"{name}.csv") for name in TABLES}


def checkpoint():
    local = Path(os.getenv("YELP_CHECKPOINT", ROOT / "runs/main/app.pt"))
    if local.is_file():
        return local
    repo = os.getenv("YELP_HF_REPO", "")
    digest = os.getenv("YELP_MODEL_SHA256", "")
    if not re.fullmatch(r"[\w.-]+/[\w.-]+", repo) or not re.fullmatch(
        "[a-f0-9]{64}", digest
    ):
        raise FileNotFoundError(
            "Set YELP_CHECKPOINT or configure YELP_HF_REPO and YELP_MODEL_SHA256."
        )
    cache = Path.home() / ".cache/yelpdl"
    cache.mkdir(parents=True, exist_ok=True)
    dest = cache / (digest + ".pt")
    if dest.exists():
        with dest.open("rb") as file:
            if hashlib.file_digest(file, "sha256").hexdigest() == digest:
                return dest
    url = f"https://huggingface.co/{repo}/resolve/main/app.pt"
    with NamedTemporaryFile(dir=cache, delete=False) as tmp:
        path = Path(tmp.name)
        try:
            sha = hashlib.sha256()
            with urlopen(url, timeout=60) as src:
                while chunk := src.read(1024 * 1024):
                    tmp.write(chunk)
                    sha.update(chunk)
            if sha.hexdigest() != digest:
                raise ValueError("Downloaded checkpoint failed the SHA-256 check.")
            tmp.close()
            path.replace(dest)
        finally:
            path.unlink(missing_ok=True)
    return dest


@st.cache_resource(show_spinner="Loading the image and review model…", max_entries=1)
def load_model():
    path = checkpoint()
    import torch
    from models import MODES, WEIGHTS, classifier, encoder

    bundle = torch.load(path, weights_only=True, map_location="cpu", mmap=True)
    net = encoder(pretrained=False)
    net.load_state_dict(bundle["encoder"])
    head = classifier(MODES[3], bundle["maps"])
    head.load_state_dict(bundle["model"])
    return net, head.eval(), WEIGHTS.transforms(), bundle["maps"]


def infer(bundle, image, text, location):
    import torch
    from models import encode

    net, head, transform, maps = bundle
    with torch.inference_mode():
        visual = net(transform(image.convert("RGB")).unsqueeze(0))
        words = torch.tensor([encode(text, maps["vocab"])])
        region = torch.tensor([maps["regions"].get(location, 0)])
        out = head(visual, words, region)
        category = out["category"].argmax().item()
        lookup = {value: key for key, value in maps["categories"].items()}
        return (
            out["sentiment"].sigmoid().item(),
            lookup.get(category, "Other"),
            1 + 4 * out["rating"].item(),
        )


def demo():
    st.subheader("Try a photo and a review")
    st.caption(
        "The demo uses the full model from the first seed. Scores are uncalibrated."
    )
    try:
        bundle = load_model()
    except Exception as error:
        st.error(
            f"Prediction unavailable. Check the checkpoint and hosting settings. {error}"
        )
        return
    samples = {
        "Positive": "The noodles were delicious and the staff made us feel welcome.",
        "Negative": "The noodles were awful and the staff made us feel unwelcome.",
        "Mixed": "The plate looked lovely but the food arrived cold and the service was slow.",
    }
    example = st.selectbox("Sample review", ["Write your own", *samples])
    text = st.text_area("Review", samples.get(example, ""), key=example)
    photo = st.file_uploader("Food photo", type=["jpg", "jpeg", "png"])
    location = st.selectbox("City and state", ["Unknown", *bundle[-1]["regions"]])
    if st.button("Predict", disabled=not (photo and text.strip())):
        try:
            with Image.open(photo) as image:
                if image.width * image.height > 16_000_000:
                    st.warning("Choose a photo under 16 megapixels.")
                    return
                p, category, rating = infer(bundle, image, text, location)
                st.image(image, width=280)
            st.markdown(
                "**Positive** means 4–5 stars. **Negative** means 1–2 stars. "
                "Three-star reviews were excluded from training."
            )
            sentiment, score = st.columns(2)
            sentiment.metric(
                "Predicted sentiment", "Positive" if p >= 0.5 else "Negative"
            )
            score.metric("Positive score", f"{p:.1%}")
            st.write(
                "Review text drove most predictions in our tests. Photos added little. "
                "One possible reason is that we paired photos and reviews by restaurant, "
                "so they can refer to different dishes."
            )
            stars, cuisine = st.columns(2)
            stars.metric("Estimated stars", f"{rating:.1f} / 5")
            cuisine.metric("Category estimate", category)
            st.caption(
                "Category and rating are auxiliary estimates. Only sentiment is evaluated here."
            )
        except Exception as error:
            st.error(f"Could not process this input. {error}")


def comparison(data, folder):
    scores = data["ablation_results"]
    st.subheader("Sentiment on unseen restaurants")
    st.caption(
        f"{scores.pairs.iloc[0]:,} pairs from {scores.restaurants.iloc[0]:,} restaurants. "
        "Bars show test means. Error bars show one sample standard deviation across training seeds. "
        "Each deterministic baseline runs once."
    )
    metric = st.radio(
        "Score",
        ["f1", "macro_f1", "accuracy", "precision", "recall"],
        horizontal=True,
        format_func=lambda s: s.replace("_", " ").upper(),
    )
    fig = px.bar(
        scores,
        x=metric,
        y="model",
        orientation="h",
        error_x=metric + "_sd",
        range_x=[0, 1],
        text_auto=".3f",
        color_discrete_sequence=["#176e74"],
    )
    fig.update_layout(
        yaxis_title=None, xaxis_title=None, height=340, margin=dict(t=10, b=5)
    )
    st.plotly_chart(fig)
    st.dataframe(scores.drop(columns=["pairs", "restaurants"]), hide_index=True)
    st.caption(
        "Positive F1 emphasizes four- and five-star reviews. Macro F1 gives each class equal weight."
    )
    with st.expander("Attention and image features"):
        st.write(
            "Mean of the largest review-token attention weight per pair. A high value indicates concentration."
        )
        st.dataframe(data["attention"], hide_index=True)
        for name in ("visual_features_tsne_sentiment", "visual_features_tsne_region"):
            path = folder / (name + ".png")
            if path.exists():
                st.image(str(path))


def gap(data):
    row = data["gap"].iloc[0]
    st.subheader("When the image and review models disagree")
    st.write(
        f"Both models assigned at least {row.threshold:.0%} to their predicted class "
        f"on {int(row.eligible):,} of {int(row.pairs):,} pairs, using scores averaged across seeds."
    )
    if row.eligible:
        st.metric(
            "Disagreement among eligible pairs", f"{row.mismatches / row.eligible:.1%}"
        )
        st.caption(
            f"{int(row.mismatches):,} disagreements. Pairing is by restaurant. The dish and visit may differ."
        )
        if row.mismatches:
            st.write(
                f"Of these disagreements, {int(row.image_positive):,} had a positive image prediction "
                f"and a negative text prediction. The text prediction matched the star group "
                f"in {int(row.text_correct):,} cases. A model that frequently predicts positive "
                "can produce this pattern even when photos convey little about the review."
            )
    by = st.radio("Group by", ["region", "cuisine"], horizontal=True)
    table = data["gap_" + by]
    display = table[table.eligible >= 10].head(15)
    if not display.empty:
        st.plotly_chart(
            px.bar(
                display,
                x="rate",
                y=by,
                orientation="h",
                hover_data=["eligible", "mismatches"],
                range_x=[0, 1],
                labels={"rate": "Disagreement rate"},
            )
        )
    st.caption(
        "Chart includes up to 15 groups with at least 10 eligible pairs. Blank rates have no qualifying pairs."
    )
    st.dataframe(table, hide_index=True)
    with st.expander("Regional variation in review labels"):
        st.write(
            "Minimum and maximum positive shares across cities with at least 10 pairs. Size counts cities."
        )
        st.dataframe(data["spread"], hide_index=True)


def main():
    st.set_page_config(page_title="Yelp sentiment study", layout="wide")
    st.title("Yelp restaurant sentiment")
    page = st.sidebar.radio(
        "Explore", ["Model comparison", "Perception gap", "Try the model"]
    )
    with st.expander("Limitations"):
        st.markdown(
            """
- Photos and reviews share a restaurant ID. They can describe different dishes, visits and customers.
- A disagreement may reflect the pairing, service, or model error. Model confidence can be miscalibrated.
- Reviews with three stars and restaurants without usable food photos are excluded. Positive reviews may dominate.
- The cuisine label is a business category proxy. Regional differences are descriptive and can reflect the restaurant mix.
- Seeds vary training on a single split. Small differences alone do not establish a regional benefit.
- Attention and t-SNE describe model behavior and features. Neither establishes cause.
"""
        )
    if page == "Try the model":
        demo()
        return
    try:
        data = load_tables()
    except (OSError, ValueError) as error:
        st.warning(f"Verified results unavailable. Check the summary files. {error}")
        return
    if page == "Model comparison":
        comparison(data, SUMMARY)
    else:
        gap(data)


if __name__ == "__main__":
    main()
