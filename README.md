<p align="center">
  <img src="assets/banner.png" alt="NYC Airbnb Price Prediction banner" width="100%">
</p>

<p align="center">
  <img src="https://img.shields.io/badge/Python-3.10+-3776AB?logo=python&logoColor=white" alt="Python">
  <img src="https://img.shields.io/badge/scikit--learn-Tree%20Models-F7931E?logo=scikitlearn&logoColor=white" alt="scikit-learn">
  <img src="https://img.shields.io/badge/Jupyter-Notebook-F37626?logo=jupyter&logoColor=white" alt="Jupyter">
  <img src="https://img.shields.io/badge/Best%20R%C2%B2-0.781-00A699" alt="R2">
  <img src="https://img.shields.io/badge/Best%20MAE-%2464.27-FF5A5F" alt="MAE">
  <img src="https://img.shields.io/badge/Data-Inside%20Airbnb%20NYC%202026-484848" alt="Data">
</p>

<h1 align="center">🏙️ Predicting NYC Airbnb Prices with Tree-Based Models</h1>

<p align="center">
  Data cleaning · leakage audit · EDA · feature engineering · Decision Tree, Random Forest &amp; Gradient Boosting · interactive price checker
</p>

---

## 📌 Table of Contents
1. [Overview](#-overview)
2. [Key Results](#-key-results)
3. [Dataset](#-dataset)
4. [Workflow](#-workflow)
5. [Exploratory Data Analysis](#-exploratory-data-analysis)
6. [Models and Tuning](#-models-and-tuning)
7. [Results in Detail](#-results-in-detail)
8. [Robustness Checks](#-robustness-checks)
9. [Interactive Price Checker](#-interactive-price-checker)
10. [Limitations](#-limitations)
11. [Repository Structure](#-repository-structure)
12. [How to Run](#-how-to-run)
13. [Authors](#-authors)

---

## 🎯 Overview

**Question:** given a listing's size, location, amenities, reviews, host details and text, what nightly price (USD) does it command?

This is a **regression** problem, so models are scored with **MAE, RMSE and R²** rather than accuracy. The goal was to beat a naive baseline, compare three tree-based models, choose the best on listings never used for training, and wrap the winner in an interactive price checker.

## 🏆 Key Results

| 🥇 Best model | 🎯 R² | 💵 MAE | 📉 RMSE |
|:---:|:---:|:---:|:---:|
| **Gradient Boosting** | **0.781** | **$64.27** | **$122.61** |

A typical prediction misses by about **$64 per night**, roughly 35% of the median price ($184). The "always predict the mean" baseline misses by $181.

<p align="center">
  <img src="assets/05_model_comparison.png" alt="Model comparison" width="95%">
</p>

## 🗂️ Dataset

**Source:** [Inside Airbnb](https://insideairbnb.com/get-the-data/), New York City, scraped 14-15 September 2026 (`listings.csv`): 29,918 listings, 90 columns.

**Why the 2026 file and not the 2019 one?** The 2019 NYC file has no bedrooms, bathrooms, guest counts or amenities, and the best model on it reached R² ≈ 0.52. The 2026 file has all of them plus review sub-scores and listing text; a quick untuned test already scored R² ≈ 0.78.

| | 2019 file | 2026 file |
|---|---:|---:|
| Listings | 48,895 | 29,918 |
| Columns | 16 | 90 |
| Guests, bedrooms, beds, baths | none | all |
| Amenities and text | title only | full lists and descriptions |
| Best R² | 0.525 | **0.781** |

## 🔄 Workflow

```mermaid
flowchart LR
    A[Inside Airbnb<br/>29,918 listings] --> B[Clean<br/>target, leakage,<br/>types, outliers]
    B --> C[EDA<br/>6 visualisations]
    C --> D[Feature engineering<br/>97 columns]
    D --> E[80/20 split<br/>sqrt target]
    E --> F[Tune 3 models<br/>5-fold CV]
    F --> G[Validate on<br/>3,843 unseen listings]
    G --> H[Robustness checks<br/>+ final model]
    H --> I[Interactive<br/>price checker]
```

### 🧹 Cleaning decisions

| Step | Finding | Decision |
|---|---|---|
| **Missing target** | 35.1% of listings have no price (10,512 of 29,918); 99.9% of listings with zero availability have none | Drop them. Never fill the target, because a guessed target makes every metric meaningless |
| **Target leakage** | `price_quote_price_per_night` equals `price` in 100% of rows; `estimated_revenue_l365d` is built from price | Drop 23 leaking, ID, URL, name and photo columns |
| **Types** | Price, percentages and bathrooms stored as text | Parse to numbers, dates and 0/1 flags |
| **Missing values** | Review fields are empty exactly when a listing has no reviews (26.1%) | `has_reviews` flag plus training-median fill inside the pipeline |
| **Outliers** | Price skewness 17.6, maximum $31,538 | Exclude prices above the 99th percentile ($2,000): 194 listings, leaving **19,212** |

### 🛠️ Feature engineering (97 columns)

- **Size:** guests, bedrooms, beds, bathrooms and per-guest ratios
- **Location:** coordinates, distance to Times Square, distance to the nearest of four hubs
- **Amenities:** 35 binary amenity flags plus an amenity count
- **Reviews, host and availability:** review volume and scores, host portfolio, stay rules
- **Text:** 30 TF-IDF/SVD components and 250 word flags from title and description
- **Encoding:** one-hot, with levels under 60 listings grouped as "infrequent"
- **No scaling:** tree models ignore it
- **Split:** random 80/20 with seed 42 (15,369 train, 3,843 validation)
- **Target:** square-root transform, predictions squared back to USD *before* any metric

| Target transform | MAE | RMSE | R² |
|---|---:|---:|---:|
| log | 66.7 | 133.7 | 0.737 |
| **sqrt** | 67.9 | 130.9 | 0.748 |
| raw | 71.6 | 130.5 | 0.750 |

Square root gave the best combined score on a hold-out taken from the training data only.

## 📊 Exploratory Data Analysis

### Price distribution
After the cap, price is still right-skewed (mean $271 against a median of $181) but nearly symmetric on a log scale, which supports modelling a transformed target.

<p align="center"><img src="assets/01_price_distribution.png" alt="Price distribution" width="90%"></p>

### Room type and borough
Room type separates price clearly, but ranges overlap a lot.

<p align="center"><img src="assets/02_room_type_borough.png" alt="Price by room type and borough" width="90%"></p>

### Geography
Manhattan and prime waterfront areas concentrate the highest prices.

<p align="center"><img src="assets/03_price_map.png" alt="Price map of NYC" width="60%"></p>

### Guests and minimum stay
Price rises with capacity and falls sharply for long minimum stays: listings with 30+ night minimums (monthly rentals) are the cheapest.

<p align="center"><img src="assets/04_guests_min_nights.png" alt="Guests and minimum nights" width="90%"></p>

## 🤖 Models and Tuning

| Model | Idea | Tuned settings |
|---|---|---|
| 🌳 **Decision Tree** | One tree of if/then splits. Interpretable baseline that overfits when deep | `max_depth=12`, `min_samples_leaf=21`, `min_samples_split=3`, `max_features=0.5` |
| 🌲 **Random Forest** | Averages many bootstrap trees with random features per split | `n_estimators=250`, `max_depth=40`, `min_samples_leaf=1`, `max_features=0.5` |
| ⚡ **Gradient Boosting** | Trees built sequentially, each fixing the last one's errors (`HistGradientBoostingRegressor`) | `learning_rate=0.021`, `max_iter=800` (early stop at 484), `max_leaf_nodes=63`, `max_depth=8`, `min_samples_leaf=10`, `l2=0.035` |

**Tuning protocol**
- Metric: RMSE in USD
- 5-fold cross-validation inside the training part only (validation set never touches tuning)
- Random search: 8 configurations per model, 40 fits each, on a 12,000-row subsample, then refit on all training rows
- Tried and rejected on a training-only hold-out: gamma loss, 100 extra amenity flags, model blending, price calibration, host-tenure features

```python
pre = ColumnTransformer([
    ("num",   SimpleImputer(strategy="median"), num_cols),
    ("cat",   OneHotEncoder(min_frequency=60,
              handle_unknown="infrequent_if_exist"), cat_cols),
    ("svd",   tfidf_svd, "name_text"),          # 30 text components
    ("words", CountVectorizer(binary=True), "name_text"),
], sparse_threshold=0.0)

model = Pipeline([("preprocessor", pre), ("model", est)])
model.fit(X_train, np.sqrt(y_train))
pred = np.square(model.predict(X_val))          # back to USD
```

## 📈 Results in Detail

Scores on **3,843 unseen listings**:

| Model | MAE | RMSE | R² | Train R² | Fit time |
|---|---:|---:|---:|---:|---:|
| Baseline: training mean | $180.97 | $262.21 | 0.000 | - | - |
| Baseline: training median | $162.98 | $277.30 | -0.118 | - | - |
| 🌳 Decision Tree | $86.02 | $157.65 | 0.639 | 0.749 | 4 s |
| 🌲 Random Forest | $65.02 | $127.87 | 0.762 | 0.961 | 156 s |
| ⚡ **Gradient Boosting** | **$64.27** | **$122.61** | **0.781** | 0.909 | 36 s |

### Which inputs matter?
Permutation importance on held-out data. **Minimum nights** is the most important input, followed by distance to the nearest hub, bedrooms and bathrooms.

<p align="center"><img src="assets/07_feature_importance.png" alt="Feature importance" width="70%"></p>

### What does each feature family add?
Gradient Boosting retrained with one group removed at a time. Size matters most; availability and stay rules and location come next.

<p align="center"><img src="assets/06_ablation.png" alt="Ablation" width="75%"></p>

| Removed group | RMSE (USD) | R² | RMSE change |
|---|---:|---:|---:|
| none (full model) | 122.61 | 0.781 | - |
| size | 145.65 | 0.691 | +23.04 |
| location | 129.59 | 0.756 | +6.98 |
| availability and stay rules | 128.51 | 0.760 | +5.91 |
| amenities | 123.16 | 0.779 | +0.56 |
| listing text | 123.04 | 0.780 | +0.44 |
| host profile and portfolio | 122.75 | 0.781 | +0.14 |
| reviews and ratings | 122.43 | 0.782 | -0.18 |

### Bias-variance behaviour
A single tree is best at depth ≈ 8; unlimited depth memorises the training set (training RMSE $1.1 against $183.6 on validation). Gradient boosting's validation error flattens smoothly as trees are added.

<p align="center"><img src="assets/08_bias_variance.png" alt="Bias-variance" width="90%"></p>

## 🛡️ Robustness Checks

- **Bootstrap intervals:** 1,000 paired resamples of the validation set show the differences between all three models are clearly different from zero.
- **Hosts held out:** when whole hosts are held out instead of random listings, Gradient Boosting R² drops from 0.781 to about 0.72-0.73. The model ranking is unchanged, but a random split is slightly flattering.
- **Error by price band:** errors grow with price in dollars, but relative to price they stay similar (about 22-30% of the median).

## 🖱️ Interactive Price Checker

The notebook includes a form-based price checker built on the saved model:

- Find a listing by link, ID or name, or tap an example
- Auto-fill all inputs from the 2026 file, or type details by hand
- Cards group location, size, amenities and reviews
- Enter a listed price to compare it with every model's prediction

> Example: listed $495 against an average prediction of $507 (-2%), inside every model's typical error.

## ⚠️ Limitations

1. **Bookable listings only.** Listings with no price (mostly unavailable ones) were removed, so results describe bookable listings.
2. **$2,000 cap.** Ultra-luxury listings are outside the model's range.
3. **Small tuning budget** (8 random-search configurations per model).
4. **Missing information.** Photos, view, exact interior quality and seasonality are not in the data, which limits accuracy at high prices.

## 📁 Repository Structure

```
IDS_PROJECT/
├── 📓 Final Project.ipynb              # Full analysis: cleaning, EDA, models, price checker
├── 📊 AIR_BNB_price_prediction.pptx    # Presentation slides
├── 🗃️ listings.csv                     # Inside Airbnb NYC listings (Sept 2026)
├── 📂 outputs/
│   ├── final_model.joblib              # Trained Gradient Boosting pipeline
│   ├── model_comparison_validation.csv # Validation metrics
│   └── feature_group_ablation.csv      # Ablation results
├── 📂 cache/                           # Cached intermediate results (speeds up re-runs)
├── 📂 assets/                          # README images
└── README.md
```

## 🚀 How to Run

```bash
# 1. Clone (large files are stored with Git LFS)
git lfs install
git clone https://github.com/<your-username>/IDS_PROJECT.git
cd IDS_PROJECT

# 2. Install dependencies
pip install numpy pandas scikit-learn matplotlib seaborn joblib jupyter ipywidgets

# 3. Open the notebook
jupyter notebook "Final Project.ipynb"
```

Use the saved model directly:

```python
import joblib
bundle = joblib.load("outputs/final_model.joblib")
# contains the fitted pipeline, target transform and feature list
```

> The notebook caches slow steps in `cache/`, so re-running is much faster than the first run.

## 👥 Authors

| Name | Roll No. |
|---|---|
| **Waleed Ahmed** | 25K-2517 |
| **Rubas Gohar** | 25K-2539 |

---

<p align="center">Data: <a href="https://insideairbnb.com">Inside Airbnb</a> · Built with scikit-learn ⭐ If you found this useful, give the repo a star!</p>
