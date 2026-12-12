from __future__ import annotations

import pickle
from pathlib import Path
from typing import Dict, Optional, Tuple

import numpy as np
import pandas as pd


RATING_MIN = 0.5
RATING_MAX = 5.0


def find_project_root(start: Optional[Path] = None) -> Path:
    start = Path.cwd() if start is None else Path(start)
    for base in (start, *start.parents):
        if (base / "data").is_dir():
            return base
    raise FileNotFoundError("Could not locate the project data directory.")


def clip_predictions(predictions: np.ndarray) -> np.ndarray:
    return np.clip(
        np.asarray(predictions, dtype=np.float32),
        RATING_MIN,
        RATING_MAX,
    )


def load_evaluation_data(
    processed_dir: Optional[Path] = None,
) -> Dict[str, pd.DataFrame]:
    if processed_dir is None:
        processed_dir = find_project_root() / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)

    train = pd.read_csv(
        processed_dir / "train_ratings.csv",
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "userIndex": "int32",
            "movieIndex": "int32",
        },
        usecols=["userId", "movieId", "rating", "userIndex", "movieIndex"],
    )
    test = pd.read_csv(
        processed_dir / "test_ratings.csv",
        dtype={
            "userId": "int32",
            "movieId": "int32",
            "rating": "float32",
            "userIndex": "int32",
            "movieIndex": "int32",
        },
        usecols=["userId", "movieId", "rating", "userIndex", "movieIndex"],
    )
    user_mapping = pd.read_csv(
        processed_dir / "user_mapping.csv",
        dtype={"userId": "int32", "userIndex": "int32"},
    )
    movie_mapping = pd.read_csv(
        processed_dir / "movie_mapping.csv",
        dtype={"movieId": "int32", "movieIndex": "int32"},
    )

    train_pairs = set(zip(train["userIndex"], train["movieIndex"]))
    test_pairs = set(zip(test["userIndex"], test["movieIndex"]))
    if train_pairs.intersection(test_pairs):
        raise ValueError("Train/test interaction leakage detected.")

    required = {"userId", "movieId", "rating", "userIndex", "movieIndex"}
    if not required.issubset(train.columns) or not required.issubset(test.columns):
        raise ValueError("Evaluation CSV schemas are invalid.")
    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("Evaluation data contains missing values.")

    n_users = len(user_mapping)
    n_movies = len(movie_mapping)
    eligible = (
        test["userIndex"].between(0, n_users - 1)
        & test["movieIndex"].between(0, n_movies - 1)
        & test["rating"].between(RATING_MIN, RATING_MAX)
    )

    return {
        "train": train,
        "test": test,
        "eligible_test": test.loc[eligible].copy(),
        "user_mapping": user_mapping,
        "movie_mapping": movie_mapping,
        "excluded_test_count": int((~eligible).sum()),
    }


def train_global_average(train: pd.DataFrame) -> Dict[str, np.float32]:
    global_mean = np.float32(train["rating"].to_numpy(dtype=np.float32).mean())
    return {"global_mean": global_mean}


def predict_global_average(
    model: Dict[str, np.float32],
    test: pd.DataFrame,
) -> np.ndarray:
    predictions = np.full(
        len(test),
        model["global_mean"],
        dtype=np.float32,
    )
    return clip_predictions(predictions)


def train_user_movie_bias(
    train: pd.DataFrame,
    n_users: int,
    n_movies: int,
    regularization: float = 20.0,
    n_iterations: int = 10,
    random_seed: int = 42,
) -> Dict[str, np.ndarray]:
    del random_seed
    ratings = train["rating"].to_numpy(dtype=np.float32)
    user_indices = train["userIndex"].to_numpy(dtype=np.int32)
    movie_indices = train["movieIndex"].to_numpy(dtype=np.int32)
    global_mean = np.float32(ratings.mean())

    user_bias = np.zeros(n_users, dtype=np.float32)
    movie_bias = np.zeros(n_movies, dtype=np.float32)

    for _ in range(n_iterations):
        residual = ratings - global_mean - movie_bias[movie_indices]
        user_sums = np.zeros(n_users, dtype=np.float32)
        np.add.at(user_sums, user_indices, residual)
        user_counts = np.bincount(
            user_indices,
            minlength=n_users,
        ).astype(np.float32)
        user_bias = user_sums / (user_counts + np.float32(regularization))

        residual = ratings - global_mean - user_bias[user_indices]
        movie_sums = np.zeros(n_movies, dtype=np.float32)
        np.add.at(movie_sums, movie_indices, residual)
        movie_counts = np.bincount(
            movie_indices,
            minlength=n_movies,
        ).astype(np.float32)
        movie_bias = movie_sums / (movie_counts + np.float32(regularization))

    return {
        "global_mean": global_mean,
        "user_bias": user_bias,
        "movie_bias": movie_bias,
        "regularization": np.float32(regularization),
        "n_iterations": np.int32(n_iterations),
    }


def predict_user_movie_bias(
    model: Dict[str, np.ndarray],
    test: pd.DataFrame,
    n_users: int,
    n_movies: int,
) -> np.ndarray:
    predictions = np.full(
        len(test),
        model["global_mean"],
        dtype=np.float32,
    )
    user_indices = test["userIndex"].to_numpy(dtype=np.int32)
    movie_indices = test["movieIndex"].to_numpy(dtype=np.int32)

    valid_users = (
        (user_indices >= 0)
        & (user_indices < n_users)
    )
    valid_movies = (
        (movie_indices >= 0)
        & (movie_indices < n_movies)
    )

    known_both = valid_users & valid_movies
    predictions[known_both] += (
        model["user_bias"][user_indices[known_both]]
        + model["movie_bias"][movie_indices[known_both]]
    )
    known_user = valid_users & ~valid_movies
    predictions[known_user] += model["user_bias"][user_indices[known_user]]
    known_movie = valid_movies & ~valid_users
    predictions[known_movie] += model["movie_bias"][movie_indices[known_movie]]

    return clip_predictions(predictions)


def load_matrix_factorization_model(
    path: Optional[Path] = None,
) -> Dict[str, np.ndarray]:
    if path is None:
        path = find_project_root() / "data" / "processed" / "matrix_factorization_model.pkl"
    with Path(path).open("rb") as handle:
        model = pickle.load(handle)
    if not isinstance(model, dict):
        raise ValueError("Invalid matrix factorization model.")
    required = {
        "global_mean",
        "user_bias",
        "movie_bias",
        "user_factors",
        "movie_factors",
    }
    if not required.issubset(model):
        raise ValueError("Matrix factorization model is missing required parameters.")
    return model


def predict_matrix_factorization(
    model: Dict[str, np.ndarray],
    test: pd.DataFrame,
) -> np.ndarray:
    n_users = model["user_factors"].shape[0]
    n_movies = model["movie_factors"].shape[0]
    predictions = np.full(
        len(test),
        model["global_mean"],
        dtype=np.float32,
    )

    user_indices = test["userIndex"].to_numpy(dtype=np.int32)
    movie_indices = test["movieIndex"].to_numpy(dtype=np.int32)
    valid_users = (user_indices >= 0) & (user_indices < n_users)
    valid_movies = (movie_indices >= 0) & (movie_indices < n_movies)
    known_both = valid_users & valid_movies

    predictions[known_both] += (
        model["user_bias"][user_indices[known_both]]
        + model["movie_bias"][movie_indices[known_both]]
        + np.sum(
            model["user_factors"][user_indices[known_both]]
            * model["movie_factors"][movie_indices[known_both]],
            axis=1,
        )
    )
    known_user = valid_users & ~valid_movies
    predictions[known_user] += model["user_bias"][user_indices[known_user]]
    known_movie = valid_movies & ~valid_users
    predictions[known_movie] += model["movie_bias"][movie_indices[known_movie]]

    return clip_predictions(predictions)


def rmse(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes do not match.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("RMSE inputs contain NaN or infinite values.")
    return float(np.sqrt(np.mean(np.square(actual - predicted))))


def mae(actual: np.ndarray, predicted: np.ndarray) -> float:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    if actual.shape != predicted.shape:
        raise ValueError("Actual and predicted shapes do not match.")
    if not np.isfinite(actual).all() or not np.isfinite(predicted).all():
        raise ValueError("MAE inputs contain NaN or infinite values.")
    return float(np.mean(np.abs(actual - predicted)))


def prediction_error_analysis(
    actual: np.ndarray,
    predicted: np.ndarray,
) -> pd.DataFrame:
    actual = np.asarray(actual, dtype=np.float64)
    predicted = np.asarray(predicted, dtype=np.float64)
    error = predicted - actual
    absolute_error = np.abs(error)
    return pd.DataFrame({
        "actual": actual,
        "predicted": predicted,
        "error": error,
        "absolute_error": absolute_error,
    })


def compare_models(
    actual: np.ndarray,
    predictions: Dict[str, np.ndarray],
) -> pd.DataFrame:
    rows = []
    for model_name, predicted in predictions.items():
        rows.append({
            "model": model_name,
            "rmse": rmse(actual, predicted),
            "mae": mae(actual, predicted),
        })
    summary = pd.DataFrame(rows)
    return summary.sort_values(
        ["rmse", "mae", "model"],
        ascending=[True, True, True],
    ).reset_index(drop=True)
