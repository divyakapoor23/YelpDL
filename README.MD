# Can a restaurant photo improve review sentiment prediction?

**[Open the live Streamlit demo](https://yelpdl-ogxvtfjf3qvzdxybnrv2xm.streamlit.app/)** · [Run locally](#streamlit-app) · [Full results](outputs/summary/ablation_results.csv)

**Review text carried most of the signal.** On restaurants the models had never seen, TF-IDF plus logistic regression scored highest. The image + text model averaged 0.9202 macro F1, close to text alone at 0.9183. Adding city and state lowered the mean to 0.9159.

This project compares a food photo, review text and city/state metadata on Yelp restaurants held out from training. The target is a review's star group. One and two stars count as negative, four and five as positive. Three-star reviews are excluded.

## Held-out results

The test set contains 4,446 pairs from 2,508 restaurants. Because 70.4% of the reviews are positive, always predicting positive earns 0.8264 positive F1 while missing every negative review. **Macro F1** gives the two classes equal weight.

| Model | Positive F1 | Macro F1 |
|---|---:|---:|
| Majority | 0.8264 | 0.4132 |
| TF-IDF + logistic regression | **0.9612** | **0.9309** |
| Image only | 0.8357 ± 0.0024 | 0.5632 ± 0.0070 |
| Text only | 0.9526 ± 0.0014 | 0.9183 ± 0.0018 |
| Image + text | 0.9541 ± 0.0031 | 0.9202 ± 0.0057 |
| Image + text + region | 0.9520 ± 0.0017 | 0.9159 ± 0.0039 |

Neural scores show mean ± sample standard deviation across seeds 42, 43 and 44 on the same split. Each deterministic baseline ran once. The difference between text alone and image + text is about the same size as the text model’s variation across seeds.

![Streamlit model comparison showing macro F1 for four neural models and two baselines](docs/model-comparison.png)

## Data and grain

**One row pairs one Yelp review with one food photo from the same restaurant.** The label comes from the review. One or two stars count as negative, four or five as positive. I excluded three-star reviews.

| Split | Restaurants | Pairs | Positive | Negative |
|---|---:|---:|---:|---:|
| Train | 11,700 | 21,123 | 14,981 | 6,142 |
| Validation | 2,507 | 4,431 | 3,166 | 1,265 |
| Test | 2,508 | 4,446 | 3,131 | 1,315 |
| **Total** | **16,715** | **30,000** | **21,278** | **8,722** |

The files share a `business_id`, but there is no reliable dish or visit identifier linking a photo to a review. I shuffled the eligible photos and reviews within each restaurant and paired them without replacement. Each restaurant contributes at most five pairs. This keeps restaurants with many photos and reviews from dominating the sample. The 30,000 rows contain 30,000 distinct photos and 30,000 distinct reviews.

## What I fixed

- **Restaurant leakage.** The earlier row-level split let the same restaurant appear in training and validation. I now split by restaurant first, then fit the vocabulary, category and region mappings, and TF-IDF on training data alone. [Overlap tests](tests.py) check every pair of splits for shared `business_id`, `review_id` and `photo_id` values. All three overlap counts were zero.
- **Repeated examples.** The earlier join paired every photo with every review. A restaurant with 20 photos and 100 reviews could produce 2,000 rows. The new pairing rule limits it to five.
- **Optimistic reporting.** I previously reported the validation F1 that selected the checkpoint. Now validation selects each checkpoint, and a separate test set scores all models once after selection. I added two baselines and repeated each neural experiment across three seeds.
- **Region comparison.** The earlier region model also received the category it was learning to predict. I removed that input so the two fusion models differ only in whether they receive city and state. I also replaced the recurrent network, so the change from historical scores reflects several changes together.

## Limitations

- A photo can show a different dish, visit or customer. This study tests whether a restaurant's photos help predict review sentiment. It leaves open whether a photo of the exact meal would help more.
- Requiring usable food photos and excluding three-star reviews narrows the sample. The model has no neutral class.
- The fusion models also learn to predict category and rating. The comparison with text alone cannot isolate how much of the difference comes from the photo.
- Three seeds measure training variability on one split. A different sample of restaurants may give different results.
- Model scores are uncalibrated. The demo uses the full model from seed 42, chosen before testing. The stronger text baseline provides a benchmark.

## Where the models disagree

For each pair, I averaged the image-only and text-only predictions separately across seeds. I counted a pair only if each model assigned its own predicted class a score of at least 0.80.

Of 4,446 test pairs, 806 passed both confidence checks. The models disagreed on 122 of those 806 (15.1%). Every disagreement had a positive image prediction and a negative text prediction. In 114 of 122, the negative text prediction matched the star group. The image classifier's tendency to predict positive is an important explanation for this pattern.

An AI-assisted visual review of 50 randomly sampled disagreements (seed 42) compared food photos with review excerpts and star groups. The primary themes were service or operations in 29, food issues in 18, positive language in two, and mixed menu advice in one. Themes can overlap and these counts reflect a single interpretation. One reviewer left before eating. Another described a burger while the paired photo showed dessert. Independent human validation remains outstanding.

## Tech stack

| Task | Tools |
|---|---|
| Data preparation | Python 3.11, pandas, NumPy, Pillow |
| Neural models | PyTorch, torchvision, frozen ResNet-18, learned word embeddings and attention |
| Baselines and evaluation | scikit-learn for TF-IDF, logistic regression, grouped splitting, metrics, PCA and t-SNE |
| Visualizations and demo | Matplotlib, Plotly, Streamlit |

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

1. **Sampling.** [data.py](data.py) streams the review file. Restaurants must have the Restaurants tag, at least three recorded reviews and a usable food photo. Reviews must exceed 15 characters after trimming. Reservoir sampling keeps up to five eligible reviews per restaurant. Split seed 42 assigns approximately 70%, 15% and 15% of restaurants to training, validation and testing.
2. **Models.** `models.py` uses a frozen ResNet-18, learned 64-dimensional word embeddings and masked image-to-word attention for fusion. Reviews use up to 150 tokens from a 20,000-entry vocabulary including padding and unknown IDs. The two fusion variants share auxiliary category and normalized star targets. Only the last adds a city/state embedding. Category is never an input.
3. **Selection.** `train.py` uses Adam, batch size 256, learning rate 0.003, up to ten epochs and patience three. The earliest checkpoint with the highest validation positive F1 wins within each run. Seeds 42, 43 and 44 vary initialization and batch order on the same cohort. The full model from seed 42 is designated for the demo in advance.
4. **Evaluation.** `evaluation.py` scores all locked models and two deterministic baselines in one final test phase. The baselines use the training majority and logistic regression over up to 50,000 TF-IDF unigrams and bigrams. The prediction threshold is 0.5.

## Interpreting the figures

Cuisine uses the first business tag other than Restaurants or Food and can include non-cuisine labels. Gap charts require ten eligible pairs per group. Regional spread describes the range of positive review shares across cities with at least ten pairs per category. Attention measures the maximum token weight averaged over examples. PCA and t-SNE use up to 1,500 sampled test image representations. All are descriptive.

## Streamlit app

From the repository root, use Python 3.11 to start the demo. The comparison and perception gap pages work with the committed summaries alone.

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

Open [localhost:8501](http://localhost:8501) and select **Model comparison** to explore the results. **Try the model** requires the checkpoint created by training at `runs/main/app.pt`, a local path in `YELP_CHECKPOINT`, or the hosted bundle described below.

For a public Hugging Face model repo, authenticate with the separate Hugging Face CLI and upload only the model files. The app bundle includes the frozen encoder, mappings and selected full head. The other files hold the individual trained heads.

```bash
hf auth login
export YELP_HF_REPO="owner/repository"
hf upload "$YELP_HF_REPO" runs/main . --repo-type model --include 'app.pt' '[0-9]*-[0-3].pt'
shasum -a 256 runs/main/app.pt
```

On Streamlit Community Cloud, select this GitHub repository, branch `main`, entry point `app.py` and Python 3.11. In app settings set top-level secrets `YELP_HF_REPO` and `YELP_MODEL_SHA256` using the repo ID and digest above. Verify cold start, prediction and memory usage in the deployed environment. Only `app.pt` is fetched. A failed download leaves the results pages usable.

**Author** [Divya Kapoor](https://github.com/divyakapoor23)
