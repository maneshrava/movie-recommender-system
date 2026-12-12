# CineScope — Movie Recommender System

> A cinematic movie-discovery experience backed by collaborative filtering, NumPy matrix factorization, and rating-prediction models.

**[▶ Live demo](https://movie-recommender-system-ddvxaa5zzfqhtyi8whzihf.streamlit.app/)** · **[View the GitHub repository](https://github.com/maneshrava/movie-recommender-system)**

> **Demo status:** The corrected URL returned HTTP 200 and served the Streamlit page shell when checked on December 12, 2026. Availability can change.

Explore the [models and measured results](#rating-prediction-models), [project architecture](#architecture), [local setup](#installation), and [deployment notes](#streamlit-community-cloud-deployment).

## Contents

- [Overview](#overview)
- [Features](#features)
- [Dataset and attribution](#dataset-and-attribution)
- [Technologies](#technologies)
- [Project workflow](#project-workflow)
- [Recommendation algorithms](#recommendation-algorithms)
- [Architecture](#architecture)
- [Application screenshots](#application-screenshots)
- [Installation and local execution](#installation)
- [Project structure](#project-structure)
- [GitHub and artifact handling](#github-and-artifact-handling)
- [Streamlit Community Cloud deployment](#streamlit-community-cloud-deployment)
- [Limitations and future work](#limitations-and-future-work)

## Overview

Finding a film is easier when recommendations can draw on patterns in a large catalogue of viewer ratings. CineScope uses historical MovieLens interactions to provide personalized movie discovery, similar-title exploration, and estimates of explicit user ratings. The Streamlit application brings these workflows together while keeping each model’s role clear:

- **Matrix Factorization** ranks unseen movies for personalized recommendations.
- **Item-based Collaborative Filtering** finds movies with similar user-rating patterns.
- **Regularized User-Movie Bias** predicts explicit ratings.
- **Global Average** is the rating-prediction baseline.

The held-out results support the User-Movie Bias model as the strongest **rating predictor** among the evaluated models. They do not establish which model has the best recommendation ranking quality: a valid ranking evaluation protocol has not yet been run.

The project combines a notebook-based data and training workflow with a reusable `RecommendationEngine` and a dark, cinematic Streamlit interface. The application loads saved models and metadata; it does not retrain them.

## Features

- Dark, responsive Streamlit discovery interface with title search and genre browsing.
- Personalized recommendations with rated movies excluded.
- Similar-movie discovery with similarity scores.
- Movie title search, catalogue metadata, and movie details.
- User/movie rating estimates, explicitly labelled as predictions.
- Model-role information and held-out RMSE/MAE comparison.
- Cached engine and catalogue loading; no training is performed by the app.

## Dataset and Attribution

This project uses the **MovieLens 20M Dataset** from GroupLens, a benchmark collection of movie ratings and related metadata. The project’s source files contain 20,000,263 ratings by 138,493 users for a catalogue of 27,278 movies. The dataset was released in April 2015 and updated in October 2016.

Dataset page and download: [GroupLens MovieLens 20M](https://grouplens.org/datasets/movielens/20m/).

Suggested citation:

> F. Maxwell Harper and Joseph A. Konstan. 2015. The MovieLens Datasets: History and Context. *ACM Transactions on Interactive Intelligent Systems*, 5(4), Article 19. https://doi.org/10.1145/2827872.

The raw dataset is not included in this repository. Download it from GroupLens and observe the dataset provider’s current terms. The project’s `.gitignore` also excludes local raw CSVs and large generated training/test splits to prevent accidental commits.

## Technologies

- Python
- NumPy
- pandas
- SciPy sparse matrices
- scikit-learn nearest neighbors
- Streamlit
- Jupyter notebooks
- pytest

The deployment/runtime packages are in `requirements.txt`. Notebook, plotting, and test dependencies are in `requirements-dev.txt`.

## Project Workflow

### Data preparation

Notebook 01 explores the ratings, movie metadata, tags, and links, and records data-quality checks.

Notebook 02 validates the input schemas and rating ranges, creates stable zero-based user/movie index mappings, calculates movie metadata, and makes a reproducible per-user 80:20 train/test split. Its recorded output reports 16,000,210 training interactions and 4,000,053 test interactions.

Notebook 03 builds the sparse user-movie and movie-user matrices from training interactions and implements item-based cosine-similarity recommendations. The training matrix has 16,000,210 observed entries and approximately 99.58% sparsity.

### Recommendation algorithms

#### Item-based Collaborative Filtering

The item-based approach compares sparse movie rating vectors using cosine distance and a brute-force scikit-learn `NearestNeighbors` model. It powers the app’s **Similar Movies** feature by finding titles with similar historical rating patterns. These neighbors are not personalized rankings.

#### NumPy Matrix Factorization

`src/matrix_factorization.py` implements biased matrix factorization in NumPy and learns its parameters with mini-batch stochastic gradient descent (SGD). The saved model was trained using 32 latent factors, 10 epochs, a 0.005 learning rate, 0.02 regularization, batch size 8,192, and random seed 42. Notebook 04 records a training time of about 1,892 seconds for the run captured there; runtime varies by machine.

This model powers **personalized recommendations**. The app excludes movies already in the user’s training history and reports the model/source with the recommendations.

#### Rating-prediction models

Notebook 05 evaluates the Global Average baseline, regularized User-Movie Bias model, and Matrix Factorization on the held-out explicit-rating test split. The bias model estimates a rating from the global mean plus regularized user and movie effects. Lower RMSE and MAE are better.

| Model | RMSE | MAE |
|---|---:|---:|
| **Regularized User-Movie Bias** | **0.859414** | **0.660122** |
| Matrix Factorization | 1.042148 | 0.832434 |
| Global Average baseline | 1.052446 | 0.841110 |

These are rating-prediction metrics, not ranking metrics. Notebook 05 explicitly records ranking evaluation as unsupported because the split does not provide complete catalogue-wide relevance judgements for every user. Therefore, the bias model’s measured advantage is limited to rating prediction; it is not claimed to have superior recommendation ranking quality.

## Architecture

### End-to-end ML pipeline

```mermaid
flowchart LR
    A[GroupLens MovieLens 20M files] --> B[Notebook 01: explore and validate]
    B --> C[Notebook 02: clean, map IDs, split by user]
    C --> D[Notebook 03: sparse matrices and item-based CF]
    C --> E[Notebook 04: NumPy matrix factorization]
    C --> F[Notebook 05: global and bias rating baselines]
    D --> G[(movie_user_matrix.npz)]
    E --> H[(matrix_factorization_model.pkl)]
    F --> I[(bias_model.pkl)]
    C --> J[(mappings, movie metadata, train/test splits)]
    G --> K[RecommendationEngine]
    H --> K
    I --> K
    J --> K
```

### Recommendation engine

```mermaid
flowchart LR
    API[RecommendationEngine] --> MF[Matrix Factorization]
    API --> CF[Item-based cosine neighbors]
    API --> BIAS[Regularized User-Movie Bias]
    API --> META[Movie metadata and ID mappings]
    MF -->|Personalized unseen-film ranking| OUT1[Structured movie results]
    CF -->|Similar movie and similarity| OUT2[Structured movie results]
    BIAS -->|Explicit rating estimate| OUT3[Prediction and model source]
    META --> MF
    META --> CF
    META --> BIAS
```

The MF artifact includes the mappings, processed movie metadata, and per-user rated movie IDs needed for recommendation inference. The bias model uses the small user/movie mapping CSVs to translate original MovieLens IDs to encoded indexes. The CF model uses the saved sparse movie-user matrix, movie mapping, and processed movie metadata.

### Streamlit application

```mermaid
flowchart TD
    USER[Browser] --> APP[Streamlit app.py]
    APP --> DISC[Discover and catalogue search]
    APP --> REC[Personalized recommendations]
    APP --> SIM[Similar movies]
    APP --> DET[Movie details]
    APP --> PRED[Rating prediction]
    APP --> INFO[Model insights]
    APP --> CACHE[Cached RecommendationEngine]
    APP --> CATALOG[Cached processed movie catalogue]
    REC --> CACHE
    SIM --> CACHE
    DET --> CACHE
    PRED --> CACHE
    CACHE --> MODELS[Saved model artifacts and mappings]
    CATALOG --> META[Processed movie metadata]
```

### Training and evaluation workflow

```mermaid
flowchart TD
    SPLIT[Train/test split by user] --> TRAIN[Training interactions only]
    SPLIT --> TEST[Held-out test interactions]
    TRAIN --> CF[Build item-user sparse matrix]
    TRAIN --> MF[Fit NumPy MF]
    TRAIN --> GLOBAL[Fit global mean baseline]
    TRAIN --> BIAS[Fit regularized user/movie biases]
    CF --> CFART[(movie_user_matrix.npz)]
    MF --> MFART[(matrix_factorization_model.pkl)]
    GLOBAL --> SCORE[Predict on eligible test rows]
    BIAS --> SCORE
    MF --> SCORE
    TEST --> SCORE
    SCORE --> METRICS[Compare RMSE and MAE]
    METRICS --> REPORT[Notebook 05 results]
    TEST -. never used for fitting .-> SCORE
```

## Application Screenshots

**Screenshot location:** `screenshots/` at the project root. Add genuine captures of the running application there when available. No genuine application screenshots are available to embed yet; no image files are referenced here, and no placeholder or generated movie imagery is used.

## Installation

### Run the application

Use Python 3.12 for the documented Streamlit Community Cloud setup (the current Community Cloud default), or another supported version compatible with the pinned packages.

```bash
python -m venv .venv
```

Activate the virtual environment:

```powershell
# Windows PowerShell
.\.venv\Scripts\Activate.ps1
```

```bash
# macOS/Linux
source .venv/bin/activate
```

Install the runtime dependencies and launch from the project root:

```bash
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

The app expects the inference artifacts listed below in `data/processed/`. It does not need the raw CSVs or the large train/test CSVs to serve recommendations.

| Runtime file | Used for |
|---|---|
| `matrix_factorization_model.pkl` | Personalized recommendations, embedded mappings and rated-item history |
| `bias_model.pkl` | User/movie rating prediction |
| `movie_user_matrix.npz` | Item-based similar-movie queries |
| `user_mapping.csv` | User ID encoding for bias prediction |
| `movie_mapping.csv` | Movie ID encoding and similarity alignment |
| `processed_movies.csv` | Catalogue and movie metadata |

The application resolves these paths relative to `app.py`; it does not depend on a developer’s machine-specific path.

### Run tests and notebooks

Install the optional development dependencies:

```bash
python -m pip install -r requirements-dev.txt
```

The complete recommender integration tests also exercise bias-model reconstruction and the train/test split. They therefore require local `train_ratings.csv` and `test_ratings.csv` in addition to the runtime artifacts. These large generated files are intentionally not tracked. To recreate them and the sparse matrices:

1. Download and extract MovieLens 20M from the official GroupLens page into `data/raw/`.
2. Run notebooks 01 and 02 to validate and preprocess the source files.
3. Run notebook 03 to recreate the sparse matrices.
4. Run `python -m pytest -q` from the project root.

Running notebook 04 retrains Matrix Factorization and is not required for app use or tests when the saved model artifact is present. The full pipeline is reproducible from the downloaded source data, but training is computationally intensive.

## Project Structure

```text
.
├── app.py
├── requirements.txt
├── requirements-dev.txt
├── .gitignore
├── .gitattributes
├── data/
│   ├── raw/                     # Download locally; excluded from Git
│   └── processed/
│       ├── bias_model.pkl
│       ├── matrix_factorization_model.pkl  # Git LFS
│       ├── movie_user_matrix.npz
│       ├── movie_mapping.csv
│       ├── processed_movies.csv
│       └── user_mapping.csv
├── notebooks/
│   ├── 01_data_exploration.ipynb
│   ├── 02_data_preprocessing.ipynb
│   ├── 03_collaborative_filtering.ipynb
│   ├── 04_matrix_factorization.ipynb
│   └── 05_model_evaluation.ipynb
├── src/
│   ├── data_loader.py            # Empty placeholder; notebook-led loading is used
│   ├── evaluation.py
│   ├── matrix_factorization.py
│   ├── preprocessing.py          # Empty placeholder; preprocessing is in notebook 02
│   ├── recommender.py
│   └── similarity.py
└── tests/
    └── test_recommender.py
```

`data/processed/train_ratings.csv`, `test_ratings.csv`, and the generated user-movie matrix are local reproducibility artifacts and are excluded by `.gitignore`.

## GitHub and Artifact Handling

The local raw CSVs occupy about 681 MiB; the processed directory occupies about 1.04 GiB. The raw ratings CSV is about 658 MiB, and the train/test splits are about 717 MiB and 179 MiB. GitHub blocks regular Git files above 100 MiB, so those datasets/splits must not be added.

The inference assets needed by the app total about 140 MiB. `matrix_factorization_model.pkl` is 89.08 MiB: GitHub warns above 50 MiB and blocks regular Git files above 100 MiB. `.gitattributes` configures this model for Git LFS; `movie_user_matrix.npz` is about 46.16 MiB and remains a regular Git file. Confirm LFS storage/quota and that the LFS object is present in the GitHub repository before deploying. Community Cloud documentation states that Git LFS works with deployed apps.

Virtual environments, Python caches, local secrets, raw MovieLens data, and large generated training/test files are ignored. Review `git status` before staging. The repository root must be this project directory; do not stage from an enclosing home-directory repository.

## Streamlit Community Cloud Deployment

CineScope is deployed on Streamlit Community Cloud: [Open the live application](https://movie-recommender-system-ddvxaa5zzfqhtyi8whzihf.streamlit.app/).

All six application pages passed live functional testing: **Discover**, **For You**, **Similar Movies**, **Movie Details**, **Rating Prediction**, and **Model Insights**.

The deployed application reuses the saved inference models and artifacts; it does not retrain them. During normal inference, the engine uses the Matrix Factorization artifact’s mappings and rated-item history, reads the two small mapping CSVs for bias prediction, and does not load the 717 MiB train split or 179 MiB test split. The item-based similarity matrix and the other required inference artifacts must be available in the deployed repository checkout. `matrix_factorization_model.pkl` is stored using Git LFS; ensure the LFS object is present and the repository has sufficient LFS quota.

Formal Streamlit Community Cloud memory benchmarking has not been performed, and no Cloud memory measurements are claimed. Cold model loading, the sparse similarity matrix, Python library overhead, and cached model objects may require substantial process memory. The app loads catalogue metadata first and loads models lazily when a feature needs them. See the [official Streamlit Community Cloud deployment documentation](https://docs.streamlit.io/deploy/streamlit-community-cloud/deploy-your-app) for platform guidance.

## Limitations and Future Work

- Recommendation ranking quality has not been measured using a valid ranking protocol.
- Personalized recommendations require a known MovieLens user ID and learned factors; unknown users return no recommendations.
- Rating predictions are estimates, not actual user ratings.
- Item similarity depends on observed training ratings; unrated movies cannot provide meaningful neighbors.
- Available metadata is limited to the project’s movie catalogue; the app has no posters or external enrichment.
- The complete dataset and training/test splits are not distributed with the project.
- Full matrix-factorization training is time-consuming; deployment reuses the saved artifact.
- `src/data_loader.py` and `src/preprocessing.py` are currently empty placeholders; the working loading/preprocessing workflow is notebook-based.
- Pickle artifacts must only be loaded from trusted sources.

Future work could add a ranking-specific evaluation protocol, cold-start onboarding, external metadata with appropriate licensing, and a measured resource profile for the chosen hosting tier.