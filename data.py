"""Build one deterministic, restaurant-disjoint cohort for all experiments."""

import json
import os
import random
from collections import defaultdict
from itertools import combinations, islice
from pathlib import Path

import pandas as pd
from sklearn.model_selection import GroupShuffleSplit

ROOT = Path(__file__).resolve().parent


def path(key, default):
    return Path(os.environ.get("YELP_" + key, default)).expanduser()


base = path("DATA_ROOT", ROOT / "Data")
tables = path("JSON_DATA_DIR", base / "Yelp JSON/yelp_dataset")
photos = path("PHOTO_DATA_DIR", base / "Yelp Photos/yelp_photos")
images = path("PHOTO_IMAGES_DIR", photos / "photos")


def rows(filename, limit=None):
    with filename.open(encoding="utf8") as stream:
        for line in islice(stream, limit):
            yield json.loads(line)


def pair(reviews, pictures, cap, seed):
    keys = ["business_id", "slot"]

    def numbered(frame, key):
        frame = frame.dropna(subset=["business_id", key]).drop_duplicates(key)
        frame = frame.sample(frac=1, random_state=seed)
        frame["slot"] = frame.groupby("business_id").cumcount()
        return frame[frame.slot < cap]

    return (
        numbered(reviews, "review_id")
        .merge(numbered(pictures, "photo_id"), on=keys, validate="one_to_one")
        .drop(columns="slot")
    )


def cohort(seed, size, cap, review_limit):
    businesses = {}
    for row in rows(
        path("BUSINESS_PATH", tables / "yelp_academic_dataset_business.json")
    ):
        tags = [x.strip() for x in (row["categories"] or "").split(",")]
        if "Restaurants" in tags and row["review_count"] >= 3:
            cuisine = next(
                (x for x in tags if x not in {"Restaurants", "Food"}), "Other"
            )
            businesses[row["business_id"]] = (row["city"] + "_" + row["state"], cuisine)
    pics = []
    for row in rows(path("PHOTO_META_PATH", photos / "photos.json")):
        bid = row["business_id"]
        if bid in businesses and row["label"] == "food":
            file = images / (row["photo_id"] + ".jpg")
            if file.is_file():
                pics.append((bid, row["photo_id"], str(file), *businesses[bid]))
    pictures = pd.DataFrame(
        pics, columns=["business_id", "photo_id", "image", "region", "cuisine"]
    )
    eligible = set(pictures.business_id)
    buckets = defaultdict(list)
    counts = defaultdict(int)
    rng = random.Random(seed)
    for row in rows(
        path("REVIEW_PATH", tables / "yelp_academic_dataset_review.json"), review_limit
    ):
        if (
            row["business_id"] in eligible
            and row["stars"] in (1, 2, 4, 5)
            and len(row["text"].strip()) > 15
        ):
            bid = row["business_id"]
            counts[bid] += 1
            candidate = (bid, row["review_id"], row["text"], row["stars"])
            if len(buckets[bid]) < cap:
                buckets[bid].append(candidate)
            else:
                slot = rng.randrange(counts[bid])
                if slot < cap:
                    buckets[bid][slot] = candidate
    reviews = [item for bucket in buckets.values() for item in bucket]
    frame = pair(
        pd.DataFrame(reviews, columns=["business_id", "review_id", "text", "stars"]),
        pictures,
        cap,
        seed,
    )
    frame["target"] = (frame.stars >= 4).astype(int)
    if len(frame) < size:
        raise ValueError(
            f"Only {len(frame)} eligible pairs. Increase --review-limit or lower --size."
        )
    from PIL import Image

    selected = []
    for index, file in frame.sample(frac=1, random_state=seed).image.items():
        try:
            with Image.open(file) as img:
                img.load()
        except OSError:
            print("Skipping unreadable photo", Path(file).name, flush=True)
            continue
        selected.append(index)
        if len(selected) == size:
            return frame.loc[selected].reset_index(drop=True)
    raise ValueError("Too few decodable photos")


def check_overlap(parts):
    for a, b in combinations(parts, 2):
        for key in ("business_id", "review_id", "photo_id"):
            if set(parts[a][key]).intersection(parts[b][key]):
                raise ValueError(f"{key} shared between {a} and {b}")


def split(frame, seed):
    def partition(df, fraction):
        splitter = GroupShuffleSplit(n_splits=1, test_size=fraction, random_state=seed)
        left, right = next(splitter.split(df, groups=df.business_id))
        return df.iloc[left], df.iloc[right]

    train, holdout = partition(frame, 0.30)
    val, test = partition(holdout, 0.5)
    parts = dict(train=train, validation=val, test=test)
    check_overlap(parts)
    return parts


def features(frame):
    import torch
    from PIL import Image
    from models import encoder, WEIGHTS

    transform = WEIGHTS.transforms()
    device = "mps" if torch.backends.mps.is_available() else "cpu"
    net = encoder().to(device)
    batches = []
    with torch.no_grad():
        for start in range(0, len(frame), 64):
            batch = []
            for file in frame.image.iloc[start : start + 64]:
                with Image.open(file) as img:
                    batch.append(transform(img.convert("RGB")))
            batches.append(net(torch.stack(batch).to(device)).cpu())
            if start % 1024 == 0:
                print("Encoded", start + len(batch), "of", len(frame), flush=True)
    return torch.cat(batches)


def prepare(folder, seed, size, cap, review_limit):
    import torch

    frame = cohort(seed, size, cap, review_limit)
    parts = split(frame, seed)
    for name, df in parts.items():
        print(name, len(df), df.business_id.nunique(), flush=True)
        df.to_pickle(folder / (name + ".pkl"))
    for name in ("train", "validation"):
        torch.save(features(parts[name]), folder / (name + ".pt"))
