from pathlib import Path
from typing import Optional, Tuple

import numpy as np
import pandas as pd
from scipy.sparse import csr_matrix, load_npz
from sklearn.neighbors import NearestNeighbors


class MovieTitleNotFoundError(ValueError):
    pass


class AmbiguousMovieTitleError(ValueError):
    pass


class MovieWithoutRatingsError(ValueError):
    pass


def find_project_root(start: Optional[Path] = None) -> Path:
    start = Path.cwd() if start is None else Path(start)
    for base in (start, *start.parents):
        if (base / "data").is_dir():
            return base
    raise FileNotFoundError("Could not locate the project data directory.")


def load_recommender_data(
    processed_dir: Optional[Path] = None,
) -> Tuple[csr_matrix, pd.DataFrame, pd.DataFrame]:
    if processed_dir is None:
        processed_dir = find_project_root() / "data" / "processed"
    else:
        processed_dir = Path(processed_dir)

    matrix_path = processed_dir / "movie_user_matrix.npz"
    mapping_path = processed_dir / "movie_mapping.csv"
    movies_path = processed_dir / "processed_movies.csv"

    matrix = load_npz(matrix_path).tocsr()
    matrix.sort_indices()

    movie_mapping = pd.read_csv(
        mapping_path,
        dtype={"movieId": "int32", "movieIndex": "int32"},
    )
    processed_movies = pd.read_csv(
        movies_path,
        dtype={
            "movieId": "int32",
            "movieIndex": "int32",
            "rating_count": "int32",
        },
    )

    required_mapping = {"movieId", "movieIndex"}
    required_movies = {"movieId", "title", "genres", "rating_count", "movieIndex"}
    if not required_mapping.issubset(movie_mapping.columns):
        raise ValueError("movie_mapping.csv has an invalid schema.")
    if not required_movies.issubset(processed_movies.columns):
        raise ValueError("processed_movies.csv has an invalid schema.")

    if not movie_mapping["movieIndex"].tolist() == list(range(len(movie_mapping))):
        raise ValueError("Movie indexes are not contiguous and zero-based.")
    aligned = movie_mapping.merge(
        processed_movies,
        on=["movieId", "movieIndex"],
        how="inner",
        validate="one_to_one",
    )
    if len(aligned) != len(movie_mapping):
        raise ValueError("Movie metadata is not aligned with movie mapping.")

    if matrix.shape[0] != len(movie_mapping):
        raise ValueError("Movie matrix row count does not match the movie mapping.")

    return matrix, movie_mapping, processed_movies


def build_similarity_model(
    movie_user_matrix: csr_matrix,
) -> NearestNeighbors:
    if not isinstance(movie_user_matrix, csr_matrix):
        movie_user_matrix = movie_user_matrix.tocsr()
    model = NearestNeighbors(
        n_neighbors=min(11, movie_user_matrix.shape[0]),
        algorithm="brute",
        metric="cosine",
        n_jobs=-1,
    )
    model.fit(movie_user_matrix)
    return model


_movie_user_matrix: Optional[csr_matrix] = None
_movie_mapping: Optional[pd.DataFrame] = None
_processed_movies: Optional[pd.DataFrame] = None
_similarity_model: Optional[NearestNeighbors] = None


def _ensure_recommender_loaded(
    processed_dir: Optional[Path] = None,
) -> None:
    global _movie_user_matrix
    global _movie_mapping
    global _processed_movies
    global _similarity_model

    if _movie_user_matrix is None or _movie_mapping is None or _processed_movies is None:
        _movie_user_matrix, _movie_mapping, _processed_movies = load_recommender_data(
            processed_dir
        )
        _similarity_model = build_similarity_model(_movie_user_matrix)


def get_similar_movies(
    movie_title: str,
    n: int = 10,
    processed_dir: Optional[Path] = None,
) -> pd.DataFrame:
    _ensure_recommender_loaded(processed_dir)

    if not isinstance(movie_title, str) or not movie_title.strip():
        raise MovieTitleNotFoundError("Movie title must be a non-empty string.")
    if not isinstance(n, int) or isinstance(n, bool) or n < 1:
        raise ValueError("n must be a positive integer.")

    assert _processed_movies is not None
    assert _movie_user_matrix is not None
    assert _movie_mapping is not None
    assert _similarity_model is not None

    exact_matches = _processed_movies[
        _processed_movies["title"].str.casefold() == movie_title.strip().casefold()
    ].copy()
    if len(exact_matches) == 0:
        raise MovieTitleNotFoundError(
            f"No movie named '{movie_title}' was found."
        )
    if len(exact_matches) > 1:
        candidate_ids = exact_matches["movieId"].tolist()
        raise AmbiguousMovieTitleError(
            f"Ambiguous title '{movie_title}'. Matching movie IDs: {candidate_ids}"
        )

    movie_row = exact_matches.iloc[0]
    query_index = int(movie_row["movieIndex"])
    if int(movie_row["rating_count"]) <= 0 or _movie_user_matrix.getrow(query_index).nnz == 0:
        raise MovieWithoutRatingsError(
            f"'{movie_row['title']}' has no training ratings."
        )

    available_count = _movie_user_matrix.shape[0] - 1
    return_count = min(n, available_count)
    k_neighbors = min(return_count + 1, _movie_user_matrix.shape[0])

    distances, indices = _similarity_model.kneighbors(
        _movie_user_matrix.getrow(query_index),
        n_neighbors=k_neighbors,
        return_distance=True,
    )
    distances = distances[0]
    indices = indices[0]

    recommendations = []
    for distance, candidate_index in zip(distances, indices):
        candidate_index = int(candidate_index)
        if candidate_index == query_index:
            continue
        similarity = float(np.clip(1.0 - float(distance), 0.0, 1.0))
        metadata = _processed_movies[
            _processed_movies["movieIndex"] == candidate_index
        ]
        if len(metadata) != 1:
            continue
        movie = metadata.iloc[0]
        recommendations.append({
            "movieId": int(movie["movieId"]),
            "title": str(movie["title"]),
            "genres": str(movie["genres"]),
            "similarity": similarity,
            "movieIndex": candidate_index,
        })

    result = pd.DataFrame(recommendations)
    if result.empty:
        return result

    result = result.sort_values(
        ["similarity", "movieIndex"],
        ascending=[False, True],
        kind="stable",
    ).head(return_count)
    result = result.drop(columns=["movieIndex"]).reset_index(drop=True)
    return result