from __future__ import annotations

import pickle
import time
from pathlib import Path
from typing import Any, Dict, Optional, Tuple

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


def load_matrix_factorization_data(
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
    processed_movies = pd.read_csv(
        processed_dir / "processed_movies.csv",
        dtype={
            "movieId": "int32",
            "movieIndex": "int32",
            "rating_count": "int32",
        },
    )

    required_train = {"userId", "movieId", "rating", "userIndex", "movieIndex"}
    required_test = {"userId", "movieId", "rating", "userIndex", "movieIndex"}
    if not required_train.issubset(train.columns):
        raise ValueError("train_ratings.csv has an invalid schema.")
    if not required_test.issubset(test.columns):
        raise ValueError("test_ratings.csv has an invalid schema.")
    if not {"userId", "userIndex"}.issubset(user_mapping.columns):
        raise ValueError("user_mapping.csv has an invalid schema.")
    if not {"movieId", "movieIndex"}.issubset(movie_mapping.columns):
        raise ValueError("movie_mapping.csv has an invalid schema.")
    if not {"movieId", "title", "genres", "rating_count", "movieIndex"}.issubset(
        processed_movies.columns
    ):
        raise ValueError("processed_movies.csv has an invalid schema.")

    if train.isna().any().any() or test.isna().any().any():
        raise ValueError("Training or test ratings contain missing values.")
    if not train["rating"].between(RATING_MIN, RATING_MAX).all():
        raise ValueError("Training ratings contain values outside the valid scale.")

    n_users = len(user_mapping)
    n_movies = len(movie_mapping)
    if not user_mapping["userIndex"].tolist() == list(range(n_users)):
        raise ValueError("User indexes are not contiguous and zero-based.")
    if not movie_mapping["movieIndex"].tolist() == list(range(n_movies)):
        raise ValueError("Movie indexes are not contiguous and zero-based.")
    if train["userIndex"].min() < 0 or train["userIndex"].max() >= n_users:
        raise ValueError("Training data contains an out-of-range user index.")
    if train["movieIndex"].min() < 0 or train["movieIndex"].max() >= n_movies:
        raise ValueError("Training data contains an out-of-range movie index.")

    train_pairs = set(zip(train["userIndex"], train["movieIndex"]))
    test_pairs = set(zip(test["userIndex"], test["movieIndex"]))
    if train_pairs.intersection(test_pairs):
        raise ValueError("Train and test contain overlapping user-movie interactions.")

    return {
        "train": train,
        "test": test,
        "user_mapping": user_mapping,
        "movie_mapping": movie_mapping,
        "processed_movies": processed_movies,
    }


def train_matrix_factorization(
    train_ratings: pd.DataFrame,
    n_users: int,
    n_movies: int,
    n_factors: int = 32,
    n_epochs: int = 10,
    learning_rate: float = 0.005,
    regularization: float = 0.02,
    batch_size: int = 8192,
    random_seed: int = 42,
) -> Dict[str, Any]:
    rng = np.random.default_rng(random_seed)

    user_indices = train_ratings["userIndex"].to_numpy(dtype=np.int32)
    movie_indices = train_ratings["movieIndex"].to_numpy(dtype=np.int32)
    ratings = train_ratings["rating"].to_numpy(dtype=np.float32)

    global_mean = np.float32(ratings.mean())
    user_factors = (
        rng.normal(0.0, 0.1, (n_users, n_factors)).astype(np.float32)
    )
    movie_factors = (
        rng.normal(0.0, 0.1, (n_movies, n_factors)).astype(np.float32)
    )
    user_bias = np.zeros(n_users, dtype=np.float32)
    movie_bias = np.zeros(n_movies, dtype=np.float32)

    n_ratings = ratings.shape[0]
    loss_history = []

    start_time = time.perf_counter()
    lr = np.float32(learning_rate)
    reg = np.float32(regularization)

    n_user_factors = np.float32(n_users * n_factors)
    n_movie_factors = np.float32(n_movies * n_factors)
    user_bias_norm = np.float32(n_users)
    movie_bias_norm = np.float32(n_movies)

    for epoch in range(n_epochs):
        shuffled = rng.permutation(n_ratings)
        for start in range(0, n_ratings, batch_size):
            batch = shuffled[start:start + batch_size]
            u = user_indices[batch]
            i = movie_indices[batch]
            r = ratings[batch]

            old_user_factors = user_factors[u]
            old_movie_factors = movie_factors[i]

            prediction = (
                global_mean
                + user_bias[u]
                + movie_bias[i]
                + np.sum(old_user_factors * old_movie_factors, axis=1)
            )
            errors = r - prediction
            batch_count = np.float32(errors.shape[0])

            user_bias_gradient = np.zeros(n_users, dtype=np.float32)
            movie_bias_gradient = np.zeros(n_movies, dtype=np.float32)
            user_factor_gradient = np.zeros(
                (n_users, n_factors), dtype=np.float32
            )
            movie_factor_gradient = np.zeros(
                (n_movies, n_factors), dtype=np.float32
            )

            np.add.at(
                user_bias_gradient,
                u,
                (errors / batch_count) - (
                    reg * user_bias[u] / user_bias_norm
                ),
            )
            np.add.at(
                movie_bias_gradient,
                i,
                (errors / batch_count) - (
                    reg * movie_bias[i] / movie_bias_norm
                ),
            )
            np.add.at(
                user_factor_gradient,
                u,
                (errors[:, None] * old_movie_factors / batch_count)
                - reg * old_user_factors / n_user_factors,
            )
            np.add.at(
                movie_factor_gradient,
                i,
                (errors[:, None] * old_user_factors / batch_count)
                - reg * old_movie_factors / n_movie_factors,
            )

            user_bias += lr * user_bias_gradient
            movie_bias += lr * movie_bias_gradient
            user_factors += lr * user_factor_gradient
            movie_factors += lr * movie_factor_gradient

        train_prediction = (
            global_mean
            + user_bias[user_indices]
            + movie_bias[movie_indices]
            + np.sum(
                user_factors[user_indices] * movie_factors[movie_indices],
                axis=1,
            )
        )
        squared_error = np.square(ratings - train_prediction)
        mean_squared_error = np.float32(squared_error.mean())
        regularized_loss = np.float32(
            0.5 * mean_squared_error
            + 0.5 * regularization
            * (
                np.sum(np.square(user_bias)) / n_users
                + np.sum(np.square(movie_bias)) / n_movies
                + np.sum(np.square(user_factors)) / n_user_factors
                + np.sum(np.square(movie_factors)) / n_movie_factors
            )
        )
        loss_history.append({
            "epoch": epoch + 1,
            "mse": float(mean_squared_error),
            "rmse": float(np.sqrt(mean_squared_error)),
            "regularized_loss": float(regularized_loss),
        })

    training_duration = time.perf_counter() - start_time

    return {
        "global_mean": global_mean,
        "user_bias": user_bias.astype(np.float32),
        "movie_bias": movie_bias.astype(np.float32),
        "user_factors": user_factors.astype(np.float32),
        "movie_factors": movie_factors.astype(np.float32),
        "n_factors": n_factors,
        "n_epochs": n_epochs,
        "learning_rate": learning_rate,
        "regularization": regularization,
        "batch_size": batch_size,
        "random_seed": random_seed,
        "loss_history": loss_history,
        "training_duration_seconds": training_duration,
    }


def predict_rating(
    model: Dict[str, Any],
    user_index: int,
    movie_index: int,
) -> float:
    n_users = model["user_factors"].shape[0]
    n_movies = model["movie_factors"].shape[0]

    prediction = np.float32(model["global_mean"])
    if 0 <= user_index < n_users:
        prediction += model["user_bias"][user_index]
        if 0 <= movie_index < n_movies:
            prediction += model["movie_bias"][movie_index]
            prediction += np.dot(
                model["user_factors"][user_index],
                model["movie_factors"][movie_index],
            )
        else:
            return float(np.clip(prediction, RATING_MIN, RATING_MAX))
    elif 0 <= movie_index < n_movies:
        prediction += model["movie_bias"][movie_index]

    return float(np.clip(prediction, RATING_MIN, RATING_MAX))


def recommend_for_user(
    model: Dict[str, Any],
    data: Optional[Dict[str, pd.DataFrame]],
    user_id: int,
    n: int = 10,
) -> pd.DataFrame:
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")

    if data is None:
        data = {}
    user_mapping = data.get("user_mapping", model.get("user_mapping"))
    movie_mapping = data.get("movie_mapping", model.get("movie_mapping"))
    processed_movies = data.get("processed_movies", model.get("processed_movies"))
    train = data.get("train", model.get("train"))

    if any(value is None for value in (
        user_mapping, movie_mapping, processed_movies
    )):
        raise ValueError(
            "Mappings and training interactions are required for recommendations."
        )

    user_rows = user_mapping.loc[user_mapping["userId"] == int(user_id)]
    if len(user_rows) == 0:
        return pd.DataFrame(columns=[
            "movieId", "title", "genres", "predicted_rating"
        ])

    user_index = int(user_rows.iloc[0]["userIndex"])
    rated_movie_ids = set(
        model.get("rated_movie_ids", {}).get(int(user_id), ())
    )
    if not rated_movie_ids and train is not None:
        rated_movie_ids = set(
            train.loc[
                train["userIndex"] == user_index,
                "movieId",
            ].astype("int32").tolist()
        )

    candidate_rows = movie_mapping[
        ~movie_mapping["movieId"].isin(rated_movie_ids)
    ].copy()
    candidate_indices = candidate_rows["movieIndex"].to_numpy(dtype=np.int32)
    candidate_movie_ids = candidate_rows["movieId"].to_numpy(dtype=np.int32)

    if len(candidate_indices) == 0:
        return pd.DataFrame(columns=[
            "movieId", "title", "genres", "predicted_rating"
        ])

    values = (
        np.float32(model["global_mean"])
        + model["user_bias"][user_index]
        + model["movie_bias"][candidate_indices]
        + np.sum(
            model["user_factors"][user_index]
            * model["movie_factors"][candidate_indices],
            axis=1,
        )
    )
    values = np.clip(values, RATING_MIN, RATING_MAX).astype(np.float32)

    candidate_result = pd.DataFrame({
        "movieId": candidate_movie_ids,
        "movieIndex": candidate_indices,
        "predicted_rating": values,
    })
    candidate_result = candidate_result.merge(
        processed_movies[["movieId", "title", "genres"]],
        on="movieId",
        how="left",
        validate="many_to_one",
    )
    candidate_result = candidate_result[
        candidate_result["title"].notna()
    ].copy()

    candidate_result = candidate_result.sort_values(
        ["predicted_rating", "movieId"],
        ascending=[False, True],
        kind="stable",
    ).head(n).reset_index(drop=True)
    return candidate_result[
        ["movieId", "title", "genres", "predicted_rating"]
    ]


def get_similar_movies_from_factors(
    model: Dict[str, Any],
    data: Optional[Dict[str, pd.DataFrame]],
    movie_title: str,
    n: int = 10,
) -> pd.DataFrame:
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")
    if not isinstance(movie_title, str) or not movie_title.strip():
        raise ValueError("movie_title must be a non-empty string.")

    if data is None:
        data = {}
    processed_movies = data.get("processed_movies", model.get("processed_movies"))
    if processed_movies is None:
        raise ValueError("Processed movie metadata is required.")
    matches = processed_movies[
        processed_movies["title"].str.casefold()
        == movie_title.strip().casefold()
    ]
    if len(matches) == 0:
        return pd.DataFrame(columns=[
            "movieId", "title", "genres", "similarity"
        ])
    if len(matches) > 1:
        raise ValueError(
            "Ambiguous movie title; matching IDs: "
            + str(matches["movieId"].tolist())
        )

    query_movie_index = int(matches.iloc[0]["movieIndex"])
    factors = model["movie_factors"]
    if query_movie_index < 0 or query_movie_index >= factors.shape[0]:
        raise ValueError("Movie index is outside learned factor dimensions.")

    query_factor = factors[query_movie_index]
    query_norm = np.float32(np.linalg.norm(query_factor))
    if query_norm == 0:
        similarities = np.zeros(factors.shape[0], dtype=np.float32)
    else:
        norms = np.linalg.norm(factors, axis=1).astype(np.float32)
        similarities = np.sum(factors * query_factor, axis=1) / (
            norms * query_norm
        )
        similarities = np.nan_to_num(
            similarities, nan=0.0, posinf=0.0, neginf=0.0
        ).astype(np.float32)

    similarities[query_movie_index] = -np.inf
    candidate_indices = np.arange(factors.shape[0], dtype=np.int32)
    order = np.argsort(-similarities, kind="stable")
    order = order[:min(n, factors.shape[0] - 1)]

    result = pd.DataFrame({
        "movieIndex": candidate_indices[order],
        "similarity": similarities[order],
    })
    result = result.merge(
        processed_movies[["movieId", "title", "genres", "movieIndex"]],
        on="movieIndex",
        how="left",
        validate="many_to_one",
    )
    result = result.sort_values(
        ["similarity", "movieId"],
        ascending=[False, True],
        kind="stable",
    ).head(n).reset_index(drop=True)
    return result[["movieId", "title", "genres", "similarity"]]


def save_model(
    model: Dict[str, Any],
    path: Optional[Path] = None,
    data: Optional[Dict[str, pd.DataFrame]] = None,
) -> Path:
    if path is None:
        path = find_project_root() / "data" / "processed" / "matrix_factorization_model.pkl"
    else:
        path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    model_to_save = dict(model)
    model_to_save.pop("train", None)
    if data is not None:
        model_to_save["user_mapping"] = data["user_mapping"].copy()
        model_to_save["movie_mapping"] = data["movie_mapping"].copy()
        model_to_save["processed_movies"] = data["processed_movies"].copy()
        rated_movie_ids: Dict[int, np.ndarray] = {}
        for user_id, group in data["train"].groupby("userId", sort=True):
            rated_movie_ids[int(user_id)] = (
                group["movieId"].astype("int32").unique()
            )
        model_to_save["rated_movie_ids"] = rated_movie_ids

    with path.open("wb") as handle:
        pickle.dump(model_to_save, handle, protocol=pickle.HIGHEST_PROTOCOL)
    return path


def load_model(path: Optional[Path] = None) -> Dict[str, Any]:
    if path is None:
        path = find_project_root() / "data" / "processed" / "matrix_factorization_model.pkl"
    else:
        path = Path(path)
    with path.open("rb") as handle:
        model = pickle.load(handle)
    if not isinstance(model, dict):
        raise ValueError("Saved matrix factorization model is invalid.")
    return model
