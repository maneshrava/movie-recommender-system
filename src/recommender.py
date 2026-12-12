from __future__ import annotations

import pickle
from pathlib import Path
from typing import Any, Dict, Optional

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix

from .evaluation import (
    predict_user_movie_bias,
    train_user_movie_bias,
)
from .matrix_factorization import (
    load_model,
    predict_rating,
    recommend_for_user,
)
from .similarity import (
    AmbiguousMovieTitleError,
    build_similarity_model,
    load_recommender_data,
)


RATING_MIN = 0.5
RATING_MAX = 5.0


def _native_value(value: Any) -> Any:
    if isinstance(value, np.integer):
        return int(value)
    if isinstance(value, np.floating):
        return float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    if pd.isna(value):
        return None
    return value


class RecommenderModelError(RuntimeError):
    pass


class UnknownUserError(ValueError):
    pass


class UnknownMovieError(ValueError):
    pass


class RecommendationEngine:
    """Unified, cached interface over the project's recommendation models."""

    def __init__(
        self,
        processed_dir: Optional[Path] = None,
        matrix_factorization_model_path: Optional[Path] = None,
        bias_model_path: Optional[Path] = None,
    ) -> None:
        if processed_dir is None:
            processed_dir = Path.cwd()
            for base in (processed_dir, *processed_dir.parents):
                if (base / "data" / "processed").is_dir():
                    processed_dir = base / "data" / "processed"
                    break
            else:
                raise FileNotFoundError(
                    "Could not locate the project data/processed directory."
                )
        self.processed_dir = Path(processed_dir)
        if not self.processed_dir.is_dir():
            raise FileNotFoundError(
                f"Processed data directory does not exist: {self.processed_dir}"
            )

        self.mf_model_path = (
            Path(matrix_factorization_model_path)
            if matrix_factorization_model_path is not None
            else self.processed_dir / "matrix_factorization_model.pkl"
        )
        self.bias_model_path = (
            Path(bias_model_path)
            if bias_model_path is not None
            else self.processed_dir / "bias_model.pkl"
        )

        self._mf_model: Optional[Dict[str, Any]] = None
        self._mf_data: Optional[Dict[str, pd.DataFrame]] = None
        self._bias_model: Optional[Dict[str, Any]] = None
        self._bias_data: Optional[Dict[str, pd.DataFrame]] = None
        self._similarity_matrix: Optional[csr_matrix] = None
        self._movie_mapping: Optional[pd.DataFrame] = None
        self._processed_movies: Optional[pd.DataFrame] = None
        self._similarity_model: Any = None

    def _load_id_mappings(self) -> Dict[str, pd.DataFrame]:
        try:
            user_mapping = pd.read_csv(
                self.processed_dir / "user_mapping.csv",
                dtype={"userId": "int32", "userIndex": "int32"},
            )
            movie_mapping = pd.read_csv(
                self.processed_dir / "movie_mapping.csv",
                dtype={"movieId": "int32", "movieIndex": "int32"},
            )
        except (OSError, pd.errors.ParserError, ValueError) as exc:
            raise RecommenderModelError(
                f"Could not load user/movie ID mappings: {exc}"
            ) from exc

        if not {"userId", "userIndex"}.issubset(user_mapping.columns):
            raise RecommenderModelError("user_mapping.csv has an invalid schema.")
        if not {"movieId", "movieIndex"}.issubset(movie_mapping.columns):
            raise RecommenderModelError("movie_mapping.csv has an invalid schema.")
        if user_mapping["userIndex"].tolist() != list(range(len(user_mapping))):
            raise RecommenderModelError(
                "User indexes are not contiguous and zero-based."
            )
        if movie_mapping["movieIndex"].tolist() != list(range(len(movie_mapping))):
            raise RecommenderModelError(
                "Movie indexes are not contiguous and zero-based."
            )
        return {
            "user_mapping": user_mapping,
            "movie_mapping": movie_mapping,
        }

    def _load_mf(self) -> tuple[Dict[str, Any], Dict[str, pd.DataFrame]]:
        if self._mf_model is None:
            if not self.mf_model_path.is_file():
                raise RecommenderModelError(
                    f"Matrix factorization model file not found: {self.mf_model_path}"
                )
            try:
                self._mf_model = load_model(self.mf_model_path)
            except (
                OSError,
                EOFError,
                pickle.UnpicklingError,
                AttributeError,
                ImportError,
                ValueError,
            ) as exc:
                raise RecommenderModelError(
                    f"Could not load matrix factorization model "
                    f"{self.mf_model_path}: {exc}"
                ) from exc
            required = {
                "global_mean",
                "user_bias",
                "movie_bias",
                "user_factors",
                "movie_factors",
            }
            if not isinstance(self._mf_model, dict) or not required.issubset(self._mf_model):
                raise RecommenderModelError(
                    "Matrix factorization model is missing required parameters."
                )
            finite_arrays = (
                "global_mean",
                "user_bias",
                "movie_bias",
                "user_factors",
                "movie_factors",
            )
            for name in finite_arrays:
                value = np.asarray(self._mf_model[name])
                if not np.isfinite(value).all():
                    raise RecommenderModelError(
                        f"Matrix factorization model contains non-finite values "
                        f"in '{name}'."
                    )
            if self._mf_model["user_factors"].ndim != 2:
                raise RecommenderModelError(
                    "Matrix factorization user_factors must be a 2-D array."
                )
            if self._mf_model["movie_factors"].ndim != 2:
                raise RecommenderModelError(
                    "Matrix factorization movie_factors must be a 2-D array."
                )
            if (
                self._mf_model["user_factors"].shape[1]
                != self._mf_model["movie_factors"].shape[1]
            ):
                raise RecommenderModelError(
                    "Matrix factorization factor dimensions do not match."
                )

        if self._mf_data is None:
            model_data_keys = {
                "user_mapping",
                "movie_mapping",
                "processed_movies",
                "rated_movie_ids",
            }
            if not model_data_keys.issubset(self._mf_model):
                raise RecommenderModelError(
                    "Matrix factorization model is missing the embedded mappings, "
                    "movie metadata, or rated-item history required for inference."
                )
            self._mf_data = {
                "user_mapping": self._mf_model["user_mapping"],
                "movie_mapping": self._mf_model["movie_mapping"],
                "processed_movies": self._mf_model["processed_movies"],
            }
            if not isinstance(self._mf_model["rated_movie_ids"], dict):
                raise RecommenderModelError(
                    "Matrix factorization rated_movie_ids must be a mapping."
                )
            if any(
                not isinstance(self._mf_data[key], pd.DataFrame)
                for key in ("user_mapping", "movie_mapping", "processed_movies")
            ):
                raise RecommenderModelError(
                    "Matrix factorization model contains invalid embedded mappings "
                    "or movie metadata."
                )

            user_mapping = self._mf_data["user_mapping"]
            movie_mapping = self._mf_data["movie_mapping"]
            processed_movies = self._mf_data["processed_movies"]
            if not {"userId", "userIndex"}.issubset(user_mapping.columns):
                raise RecommenderModelError(
                    "Embedded user mapping has an invalid schema."
                )
            if not {"movieId", "movieIndex"}.issubset(movie_mapping.columns):
                raise RecommenderModelError(
                    "Embedded movie mapping has an invalid schema."
                )
            required_movies = {"movieId", "movieIndex", "title", "genres"}
            if not required_movies.issubset(processed_movies.columns):
                raise RecommenderModelError(
                    "Embedded processed movie metadata has an invalid schema."
                )
            if user_mapping["userIndex"].tolist() != list(
                range(len(user_mapping))
            ):
                raise RecommenderModelError(
                    "Embedded user indexes are not contiguous and zero-based."
                )
            if movie_mapping["movieIndex"].tolist() != list(
                range(len(movie_mapping))
            ):
                raise RecommenderModelError(
                    "Embedded movie indexes are not contiguous and zero-based."
                )
            n_users = len(self._mf_data["user_mapping"])
            n_movies = len(self._mf_data["movie_mapping"])
            if self._mf_model["user_factors"].shape[0] != n_users:
                raise RecommenderModelError(
                    "Matrix factorization user dimensions do not match user mapping."
                )
            if self._mf_model["movie_factors"].shape[0] != n_movies:
                raise RecommenderModelError(
                    "Matrix factorization movie dimensions do not match movie mapping."
                )
            if len(processed_movies) != n_movies:
                raise RecommenderModelError(
                    "Matrix factorization movie metadata does not match movie mapping."
                )
        return self._mf_model, self._mf_data

    def _load_similarity(self) -> tuple[csr_matrix, pd.DataFrame, pd.DataFrame, Any]:
        if self._similarity_matrix is None:
            try:
                (
                    self._similarity_matrix,
                    self._movie_mapping,
                    self._processed_movies,
                ) = load_recommender_data(self.processed_dir)
                if not np.isfinite(self._similarity_matrix.data).all():
                    raise RecommenderModelError(
                        "Item similarity matrix contains non-finite values."
                    )
                self._similarity_model = build_similarity_model(
                    self._similarity_matrix
                )
            except RecommenderModelError:
                raise
            except (OSError, pd.errors.ParserError, ValueError) as exc:
                raise RecommenderModelError(
                    f"Could not load item-based similarity data: {exc}"
                ) from exc
        assert self._similarity_matrix is not None
        assert self._movie_mapping is not None
        assert self._processed_movies is not None
        return (
            self._similarity_matrix,
            self._movie_mapping,
            self._processed_movies,
            self._similarity_model,
        )

    def _load_bias(self) -> tuple[Dict[str, Any], Dict[str, pd.DataFrame]]:
        if self._bias_model is None:
            if self.bias_model_path.is_file():
                try:
                    with self.bias_model_path.open("rb") as handle:
                        model = pickle.load(handle)
                except (
                    OSError,
                    EOFError,
                    pickle.UnpicklingError,
                    AttributeError,
                    ImportError,
                    ValueError,
                ) as exc:
                    raise RecommenderModelError(
                        f"Could not load bias model {self.bias_model_path}: {exc}"
                    ) from exc
                if not isinstance(model, dict):
                    raise RecommenderModelError(
                        f"Bias model file is invalid: {self.bias_model_path}"
                    )
                required = {"global_mean", "user_bias", "movie_bias"}
                if not required.issubset(model):
                    raise RecommenderModelError(
                        "Bias model is missing required parameters "
                        "(global_mean, user_bias, movie_bias)."
                    )
                for name in ("global_mean", "user_bias", "movie_bias"):
                    if not np.isfinite(np.asarray(model[name])).all():
                        raise RecommenderModelError(
                            f"Bias model contains non-finite values in '{name}'."
                        )
                if (
                    np.asarray(model["user_bias"]).ndim != 1
                    or np.asarray(model["movie_bias"]).ndim != 1
                ):
                    raise RecommenderModelError(
                        "Bias model user_bias and movie_bias must be 1-D arrays."
                    )
                self._bias_model = model
            else:
                # The bias model is not separately persisted in older projects.
                # Reconstruct the exact notebook configuration once, then cache it.
                try:
                    self._bias_data = self._load_id_mappings()
                    train = pd.read_csv(
                        self.processed_dir / "train_ratings.csv",
                        dtype={
                            "userIndex": "int32",
                            "movieIndex": "int32",
                            "rating": "float32",
                        },
                        usecols=["userIndex", "movieIndex", "rating"],
                    )
                    n_users = len(self._bias_data["user_mapping"])
                    n_movies = len(self._bias_data["movie_mapping"])
                    self._bias_model = train_user_movie_bias(
                        train,
                        n_users=n_users,
                        n_movies=n_movies,
                        regularization=20.0,
                        n_iterations=10,
                        random_seed=42,
                    )
                    for name in ("global_mean", "user_bias", "movie_bias"):
                        if not np.isfinite(
                            np.asarray(self._bias_model[name])
                        ).all():
                            raise RecommenderModelError(
                                "Reconstructed bias model contains non-finite values."
                            )
                    self.bias_model_path.parent.mkdir(parents=True, exist_ok=True)
                    with self.bias_model_path.open("wb") as handle:
                        pickle.dump(
                            self._bias_model,
                            handle,
                            protocol=pickle.HIGHEST_PROTOCOL,
                        )
                except (OSError, pd.errors.ParserError, ValueError) as exc:
                    raise RecommenderModelError(
                        f"Could not create bias model: {exc}"
                    ) from exc

        if self._bias_data is None:
            self._bias_data = self._load_id_mappings()
            n_users = len(self._bias_data["user_mapping"])
            n_movies = len(self._bias_data["movie_mapping"])
            if len(self._bias_model["user_bias"]) != n_users:
                raise RecommenderModelError(
                    "Bias model user dimensions do not match user mapping."
                )
            if len(self._bias_model["movie_bias"]) != n_movies:
                raise RecommenderModelError(
                    "Bias model movie dimensions do not match movie mapping."
                )
        return self._bias_model, self._bias_data

    def get_personalized_recommendations(
        self,
        user_id: int,
        n: int = 10,
    ) -> pd.DataFrame:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer.")
        if not isinstance(user_id, int):
            raise ValueError("user_id must be an integer.")

        model, data = self._load_mf()
        user_mapping = data["user_mapping"]
        if not (user_mapping["userId"] == user_id).any():
            return pd.DataFrame(columns=[
                "movieId", "title", "genres", "predicted_rating",
                "model", "source",
            ])

        result = recommend_for_user(model, data, user_id=user_id, n=n)
        if result.empty:
            return result.assign(
                model="matrix_factorization",
                source="matrix_factorization",
            )

        result = result.drop_duplicates(subset=["movieId"], keep="first").head(n)
        result["model"] = "matrix_factorization"
        result["source"] = "matrix_factorization"
        return result.reset_index(drop=True)

    recommend_for_user = get_personalized_recommendations

    def get_similar_movies(
        self,
        movie_title: str,
        n: int = 10,
    ) -> pd.DataFrame:
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer.")
        if not isinstance(movie_title, str) or not movie_title.strip():
            raise UnknownMovieError("movie_title must be a non-empty string.")

        matrix, _, processed_movies, model = self._load_similarity()
        exact = processed_movies[
            processed_movies["title"].str.casefold()
            == movie_title.strip().casefold()
        ]
        if len(exact) == 0:
            raise UnknownMovieError(
                f"No movie named '{movie_title}' was found."
            )
        if len(exact) > 1:
            raise AmbiguousMovieTitleError(
                f"Ambiguous title '{movie_title}'. "
                f"Matching movie IDs: {exact['movieId'].tolist()}"
            )

        row = exact.iloc[0]
        query_index = int(row["movieIndex"])
        if int(row["rating_count"]) <= 0 or matrix.getrow(query_index).nnz == 0:
            raise RecommenderModelError(
                f"'{row['title']}' has no training ratings."
            )

        available_count = matrix.shape[0] - 1
        return_count = min(n, available_count)
        k_neighbors = min(return_count + 1, matrix.shape[0])
        distances, indices = model.kneighbors(
            matrix.getrow(query_index),
            n_neighbors=k_neighbors,
            return_distance=True,
        )

        recommendations = []
        seen_ids = set()
        for distance, candidate_index in zip(distances[0], indices[0]):
            candidate_index = int(candidate_index)
            if candidate_index == query_index:
                continue
            metadata = processed_movies[
                processed_movies["movieIndex"] == candidate_index
            ]
            if len(metadata) != 1:
                continue
            movie = metadata.iloc[0]
            movie_id = int(movie["movieId"])
            if movie_id in seen_ids:
                continue
            seen_ids.add(movie_id)
            recommendations.append({
                "movieId": movie_id,
                "title": str(movie["title"]),
                "genres": str(movie["genres"]),
                "similarity": float(np.clip(1.0 - float(distance), 0.0, 1.0)),
            })
            if len(recommendations) >= return_count:
                break

        result = pd.DataFrame(recommendations)
        if result.empty:
            return pd.DataFrame(columns=[
                "movieId", "title", "genres", "similarity",
                "model", "source",
            ])
        result = result.sort_values(
            ["similarity", "movieId"],
            ascending=[False, True],
            kind="stable",
        ).head(return_count).reset_index(drop=True)
        result["model"] = "item_based_collaborative_filtering"
        result["source"] = "item_based_collaborative_filtering"
        return result

    get_similar_movies_by_title = get_similar_movies

    def predict_rating(
        self,
        user_id: int,
        movie_id: int,
    ) -> Dict[str, Any]:
        if not isinstance(user_id, int):
            raise ValueError("user_id must be an integer.")
        if not isinstance(movie_id, int):
            raise ValueError("movie_id must be an integer.")

        model, data = self._load_bias()
        user_rows = data["user_mapping"].loc[
            data["user_mapping"]["userId"] == user_id
        ]
        movie_rows = data["movie_mapping"].loc[
            data["movie_mapping"]["movieId"] == movie_id
        ]
        user_index = int(user_rows.iloc[0]["userIndex"]) if len(user_rows) else -1
        movie_index = int(movie_rows.iloc[0]["movieIndex"]) if len(movie_rows) else -1
        test = pd.DataFrame({
            "userIndex": np.array([user_index], dtype=np.int32),
            "movieIndex": np.array([movie_index], dtype=np.int32),
        })
        value = float(predict_user_movie_bias(
            model,
            test,
            n_users=len(model["user_bias"]),
            n_movies=len(model["movie_bias"]),
        )[0])
        return {
            "userId": user_id,
            "movieId": movie_id,
            "predicted_rating": value,
            "model": "regularized_user_movie_bias",
            "source": "regularized_user_movie_bias",
            "known_user": user_index >= 0,
            "known_movie": movie_index >= 0,
        }

    def search_movies(
        self,
        query: str,
        n: int = 10,
    ) -> pd.DataFrame:
        if not isinstance(query, str) or not query.strip():
            raise ValueError("query must be a non-empty string.")
        if not isinstance(n, int) or isinstance(n, bool) or n < 1:
            raise ValueError("n must be a positive integer.")
        _, _, processed_movies, _ = self._load_similarity()
        needle = query.strip().casefold()
        result = processed_movies[
            processed_movies["title"].fillna("").str.casefold().str.contains(
                needle,
                regex=False,
            )
        ].copy()
        result = result.drop_duplicates(subset=["movieId"], keep="first")
        result = result.sort_values(
            ["title", "movieId"],
            kind="stable",
        ).head(n).reset_index(drop=True)
        return result[["movieId", "title", "genres", "rating_count"]]

    search_movies_by_title = search_movies

    def get_movie_details(
        self,
        movie_id: Optional[int] = None,
        title: Optional[str] = None,
    ) -> Dict[str, Any]:
        if (movie_id is None) == (title is None):
            raise ValueError("Provide exactly one of movie_id or title.")
        _, _, processed_movies, _ = self._load_similarity()
        if movie_id is not None:
            if not isinstance(movie_id, int):
                raise ValueError("movie_id must be an integer.")
            matches = processed_movies[
                processed_movies["movieId"] == movie_id
            ]
        else:
            if not isinstance(title, str) or not title.strip():
                raise ValueError("title must be a non-empty string.")
            matches = processed_movies[
                processed_movies["title"].str.casefold()
                == title.strip().casefold()
            ]
        if matches.empty:
            raise UnknownMovieError(
                f"No movie found for movie_id={movie_id}, title={title}."
            )
        if len(matches) > 1:
            raise AmbiguousMovieTitleError(
                f"Ambiguous movie title '{title}'."
            )
        return {
            str(key): _native_value(value)
            for key, value in matches.iloc[0].to_dict().items()
        }


# Module-level convenience interface.
_default_engine: Optional[RecommendationEngine] = None


def get_engine(processed_dir: Optional[Path] = None) -> RecommendationEngine:
    global _default_engine
    if processed_dir is not None:
        return RecommendationEngine(processed_dir)
    if _default_engine is None:
        _default_engine = RecommendationEngine()
    return _default_engine


def get_personalized_recommendations(
    user_id: int,
    n: int = 10,
    processed_dir: Optional[Path] = None,
) -> pd.DataFrame:
    engine = RecommendationEngine(processed_dir) if processed_dir is not None else get_engine()
    return engine.get_personalized_recommendations(user_id=user_id, n=n)


def get_similar_movies(
    movie_title: str,
    n: int = 10,
    processed_dir: Optional[Path] = None,
) -> pd.DataFrame:
    engine = RecommendationEngine(processed_dir) if processed_dir is not None else get_engine()
    return engine.get_similar_movies(movie_title=movie_title, n=n)


def predict_rating(
    user_id: int,
    movie_id: int,
    processed_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    engine = RecommendationEngine(processed_dir) if processed_dir is not None else get_engine()
    return engine.predict_rating(user_id=user_id, movie_id=movie_id)


def search_movies(
    query: str,
    n: int = 10,
    processed_dir: Optional[Path] = None,
) -> pd.DataFrame:
    engine = RecommendationEngine(processed_dir) if processed_dir is not None else get_engine()
    return engine.search_movies(query=query, n=n)


def get_movie_details(
    movie_id: Optional[int] = None,
    title: Optional[str] = None,
    processed_dir: Optional[Path] = None,
) -> Dict[str, Any]:
    engine = RecommendationEngine(processed_dir) if processed_dir is not None else get_engine()
    return engine.get_movie_details(movie_id=movie_id, title=title)