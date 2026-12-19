# Can a restaurant photo improve review sentiment prediction?

This academic project compares a food photo, review text and city/state metadata on Yelp restaurants held out from training. The target is a review's star group. One and two stars count as negative, four and five as positive. Three-star reviews are excluded.

## Held-out results

TF-IDF plus logistic regression had the highest positive and macro F1 on the 4,446 test pairs. Adding region did not improve mean F1. The small difference between text alone and image plus text is comparable to the variation across seeds.

| Model | Positive F1 | Macro F1 |
|---|---:|---:|
| Majority | 0.8264 | 0.4132 |
| TF-IDF + logistic regression | **0.9612** | **0.9309** |
| Image only | 0.8357 ± 0.0024 | 0.5632 ± 0.0070 |
| Text only | 0.9526 ± 0.0014 | 0.9183 ± 0.0026 |
| Image + text | 0.9541 ± 0.0031 | 0.9202 ± 0.0057 |
| Image + text + region | 0.9520 ± 0.0017 | 0.9159 ± 0.0039 |

Neural scores show mean ± sample SD across three seeds. [Full metrics](outputs/summary/ablation_results.csv) include precision, recall and accuracy.

### What the disagreements show

Of 4,446 test pairs, 806 passed both confidence checks. The models disagreed on 122 of those 806 (15.1%). Every disagreement had a positive image prediction and a negative text prediction. In 114 of 122, the negative text prediction matched the star group. The image classifier's tendency to predict positive is an important explanation for this pattern.

An AI-assisted visual review of 50 randomly sampled disagreements (seed 42) compared food photos with review excerpts and star groups. The primary themes were service or operations in 29, food issues in 18, positive language in two, and mixed menu advice in one. Themes can overlap and these counts reflect a single interpretation. One reviewer left before eating. Another described a burger while the paired photo showed dessert. Independent human validation remains outstanding.

## Data setup

Download both the JSON and photos archives from the [Yelp Open Dataset](https://www.yelp.com/dataset/download) and read the accompanying `Dataset_User_Agreement.pdf`. Use these data for **academic, non-commercial use only**. Keep raw files, examples, identifiers, audit sheets and per-pair predictions private. Follow the applicable Yelp terms for any distribution.

Extract the files under the repository as shown below, or point the environment variables at your copy.

```text
Data/
  Yelp JSON/yelp_dataset/
    yelp_academic_dataset_business.json
    yelp_academic_dataset_review.json
  Yelp Photos/yelp_photos/
    photos.json
    photos/<photo_id>.jpg
```

```bash
export YELP_DATA_ROOT="/absolute/path/to/Data"
export YELP_JSON_DATA_DIR="$YELP_DATA_ROOT/Yelp JSON/yelp_dataset"
export YELP_PHOTO_DATA_DIR="$YELP_DATA_ROOT/Yelp Photos/yelp_photos"
```

Individual overrides are `YELP_BUSINESS_PATH`, `YELP_REVIEW_PATH`, `YELP_PHOTO_META_PATH` and `YELP_PHOTO_IMAGES_DIR`. None are required for the default layout.

## Reproduce the study

Use Python 3.11. The first run needs torchvision's ImageNet ResNet-18 weights, which are downloaded automatically if absent.

```bash
python -m pip install -r requirements-train.txt
python train.py
python -m unittest -v
```

The command creates `runs/main/`. Use `python train.py --folder runs/replication` for another run. Each seed and model gets a JSON record containing its settings, validation history, selected epoch and test metrics. The numeric suffixes 0 through 3 follow the model order in `models.py`. The folder also holds `protocol.json`, `settings.json`, `metrics.json`, checkpoints, the inference bundle, local audit data and `summary/`. Review the summaries before copying that directory to `outputs/summary/`. Only six named aggregate CSVs are allowed through Git.

1. **Sampling.** `data.py` streams the full review file. Eligible restaurants have the Restaurants tag, at least three recorded reviews and usable food photography. Text must exceed 15 characters. Reservoir sampling keeps at most five eligible reviews per business. Shuffled photos and reviews are paired without replacement within each restaurant, capped at five. The final sample contains 30,000 decodable pairs.
2. **Isolation.** A fixed seed of 42 partitions restaurants approximately 70/15/15. Every pair of splits is checked for shared business, review or photo IDs. The final train, validation and test splits contain 21,123, 4,431 and 4,446 pairs from 11,700, 2,507 and 2,508 restaurants respectively. Vocabulary, categories, regions and TF-IDF are fitted on training data alone.
3. **Models.** `models.py` uses a frozen ResNet-18, learned 64-dimensional word embeddings and masked image-to-word attention for fusion. Reviews use up to 150 tokens from a 20,000-entry vocabulary including padding and unknown IDs. The two fusion variants share auxiliary category and normalized star targets. Only the last adds a city/state embedding. Category is never an input. This compact architecture replaces the earlier recurrent network, so the difference from historical scores cannot be attributed solely to leakage.
4. **Selection.** `train.py` uses Adam, batch size 256, learning rate 0.003, up to ten epochs and patience three. The earliest checkpoint with the highest validation positive F1 wins within each run. Seeds 42, 43 and 44 vary initialization and batch order on the same cohort. The full model from seed 42 is designated for the demo in advance.
5. **Evaluation.** `evaluation.py` scores all locked models and two deterministic baselines in one final test phase. The baselines use the training majority and logistic regression over up to 50,000 TF-IDF unigrams and bigrams. The prediction threshold is 0.5. Seed SD measures training variation on this split. It does not quantify uncertainty across different restaurant samples.

## Interpreting the figures

The perception gap measures disagreement between the image-only and text-only classifiers. Average each model's positive probability over seeds first. Include a pair only when both models give their own predicted class at least 0.80. These scores are uncalibrated. **Photos and reviews are paired at restaurant level. The dish, customer and visit may differ.** Service, price and model errors can also produce disagreement. A disagreement cannot establish misleading presentation or a dissatisfied customer.

Cuisine uses the first business tag other than Restaurants or Food and can include non-cuisine labels. Gap charts require ten eligible pairs per group. Regional spread describes the range of positive review shares across cities with at least ten pairs per category. Attention measures the maximum token weight averaged over examples. PCA and t-SNE use up to 1,500 sampled test image representations. All are descriptive.

## Streamlit app

```bash
python -m pip install -r requirements.txt
streamlit run app.py
```

The dashboard uses Streamlit, Plotly and pandas. Prediction loads PyTorch, torchvision and Pillow with the first request. The app reads committed summaries without access to the dataset. For local inference it uses `runs/main/app.pt` or `YELP_CHECKPOINT`.

For a public Hugging Face model repo, authenticate with the separate Hugging Face CLI and upload only the model files. The app bundle includes the frozen encoder, mappings and selected full head. The other files hold the individual trained heads.

```bash
hf auth login
export YELP_HF_REPO="owner/repository"
hf upload "$YELP_HF_REPO" runs/main . --repo-type model --include 'app.pt' '[0-9]*-[0-3].pt'
shasum -a 256 runs/main/app.pt
```

On Streamlit Community Cloud, select this GitHub repository, branch `main`, entry point `app.py` and Python 3.11. In app settings set top-level secrets `YELP_HF_REPO` and `YELP_MODEL_SHA256` using the repo ID and digest above. Verify cold start, prediction and memory usage in the deployed environment. Only `app.pt` is fetched. A failed download leaves the results pages usable.

**Author** [Divya Kapoor](https://github.com/divyakapoor23)
