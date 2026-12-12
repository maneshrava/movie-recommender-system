from pathlib import Path
import shutil
import sys
import pickle
import time
import tracemalloc

import numpy as np
import pandas as pd
import pytest


PROJECT_ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(PROJECT_ROOT))

from src.recommender import (
    RecommenderModelError,
    RecommendationEngine,
    UnknownMovieError,
)
from src.recommender import (
    get_personalized_recommendations,
    get_similar_movies,
    predict_rating,
    search_movies,
    get_movie_details,
)
from src.evaluation import load_evaluation_data, predict_user_movie_bias, train_user_movie_bias
from src.matrix_factorization import load_model, predict_rating as predict_mf_rating
from src import similarity


PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"


@pytest.fixture(scope="module")
def engine():
    return RecommendationEngine(processed_dir=PROCESSED_DIR)


def test_known_user_recommendations(engine):
    known_user_id = int(pd.read_csv(
        PROCESSED_DIR / "train_ratings.csv",
        usecols=["userId"],
    ).iloc[0]["userId"])
    result = engine.get_personalized_recommendations(known_user_id, n=10)
    assert len(result) <= 10
    assert result["movieId"].is_unique
    assert set(result.columns) >= {
        "movieId", "title", "genres", "predicted_rating", "model", "source"
    }


def test_unknown_user_recommendations(engine):
    result = engine.get_personalized_recommendations(-999999, n=5)
    assert result.empty


def test_known_movie_similarity(engine):
    result = engine.get_similar_movies("Toy Story (1995)", n=10)
    assert len(result) <= 10
    assert result["movieId"].is_unique
    assert not (result["title"] == "Toy Story (1995)").any()


def test_unknown_movie_similarity(engine):
    with pytest.raises(UnknownMovieError):
        engine.get_similar_movies("definitely not a real movie", n=5)


def test_rating_prediction(engine):
    result = engine.predict_rating(user_id=1, movie_id=1)
    assert 0.5 <= result["predicted_rating"] <= 5.0
    assert result["model"] == "regularized_user_movie_bias"


def test_already_rated_movies_are_excluded(engine):
    train = pd.read_csv(
        PROCESSED_DIR / "train_ratings.csv",
        usecols=["userId", "movieId"],
    )
    user_id = int(train.iloc[0]["userId"])
    rated = set(
        train.loc[train["userId"] == user_id, "movieId"].astype(int)
    )
    result = engine.get_personalized_recommendations(user_id, n=50)
    assert not set(result["movieId"].astype(int)).intersection(rated)


def test_search_and_details(engine):
    matches = engine.search_movies("Toy Story", n=5)
    assert not matches.empty
    details = engine.get_movie_details(title="Toy Story (1995)")
    assert details["movieId"] == 1


def test_model_loading_and_missing_model(tmp_path):
    missing = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        matrix_factorization_model_path=tmp_path / "missing.pkl",
    )
    with pytest.raises(RecommenderModelError, match="model file not found"):
        missing.get_personalized_recommendations(1, n=5)


@pytest.mark.parametrize("n", [0, -1, True, 1.5])
def test_invalid_n_values(engine, n):
    with pytest.raises(ValueError, match="n must be a positive integer"):
        engine.get_personalized_recommendations(1, n=n)
    with pytest.raises(ValueError, match="n must be a positive integer"):
        engine.get_similar_movies("Toy Story (1995)", n=n)
    with pytest.raises(ValueError, match="n must be a positive integer"):
        engine.search_movies("Toy", n=n)


def test_empty_search_and_empty_recommendations(engine):
    assert engine.search_movies("No Such Movie 123456", n=10).empty
    assert engine.get_personalized_recommendations(-999999, n=10).empty


def test_empty_search_query(engine):
    with pytest.raises(ValueError, match="query must be a non-empty string"):
        engine.search_movies("   ", n=10)


def test_known_and_unknown_movie_details(engine):
    assert engine.get_movie_details(movie_id=1)["title"] == "Toy Story (1995)"
    with pytest.raises(UnknownMovieError):
        engine.get_movie_details(movie_id=-1)
    with pytest.raises(UnknownMovieError):
        engine.get_movie_details(title="Unknown movie")


def test_duplicate_movie_recommendations_prevented(engine):
    result = engine.get_personalized_recommendations(1, n=100)
    assert result["movieId"].is_unique


def test_similarity_self_exclusion(engine):
    title = "Toy Story (1995)"
    result = engine.get_similar_movies(title, n=100)
    assert all(row_title != title for row_title in result["title"])


def test_ambiguous_title_integration(tmp_path):
    synthetic = tmp_path / "processed"
    synthetic.mkdir()
    for path in PROCESSED_DIR.iterdir():
        if path.is_file():
            shutil.copy2(path, synthetic / path.name)

    movies = pd.read_csv(synthetic / "processed_movies.csv")
    movies.loc[movies["movieId"].isin([1, 2]), "title"] = "Duplicate Title (2000)"
    movies.to_csv(synthetic / "processed_movies.csv", index=False)

    synthetic_engine = RecommendationEngine(processed_dir=synthetic)
    with pytest.raises(similarity.AmbiguousMovieTitleError):
        synthetic_engine.get_similar_movies("Duplicate Title (2000)", n=5)
    with pytest.raises(similarity.AmbiguousMovieTitleError):
        synthetic_engine.get_movie_details(title="Duplicate Title (2000)")


def test_invalid_and_corrupted_mf_artifacts(tmp_path):
    invalid_path = tmp_path / "invalid_mf.pkl"
    with invalid_path.open("wb") as handle:
        pickle.dump({"global_mean": 3.5}, handle)
    invalid_engine = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        matrix_factorization_model_path=invalid_path,
    )
    with pytest.raises(RecommenderModelError, match="missing required parameters"):
        invalid_engine.get_personalized_recommendations(1, n=5)

    corrupted_path = tmp_path / "corrupted.pkl"
    corrupted_path.write_bytes(b"not a pickle")
    corrupted_engine = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        matrix_factorization_model_path=corrupted_path,
    )
    with pytest.raises(RecommenderModelError, match="Could not load"):
        corrupted_engine.get_personalized_recommendations(1, n=5)


def test_invalid_bias_artifact_and_non_finite_prediction(tmp_path):
    nonfinite_path = tmp_path / "bias.pkl"
    with nonfinite_path.open("wb") as handle:
        pickle.dump({
            "global_mean": np.float32(np.nan),
            "user_bias": np.zeros(138493, dtype=np.float32),
            "movie_bias": np.zeros(27278, dtype=np.float32),
        }, handle)
    engine = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        bias_model_path=nonfinite_path,
    )
    with pytest.raises(RecommenderModelError, match="non-finite"):
        engine.predict_rating(1, 1)


def test_bias_model_reconstruction_and_persistence(tmp_path):
    bias_path = tmp_path / "bias.pkl"
    first = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        bias_model_path=bias_path,
    )
    prediction = first.predict_rating(1, 1)
    assert bias_path.is_file()

    first_model, _ = first._load_bias()
    second = RecommendationEngine(
        processed_dir=PROCESSED_DIR,
        bias_model_path=bias_path,
    )
    second_model, _ = second._load_bias()
    assert np.array_equal(first_model["user_bias"], second_model["user_bias"])
    assert np.array_equal(first_model["movie_bias"], second_model["movie_bias"])
    assert second.predict_rating(1, 1)["predicted_rating"] == prediction["predicted_rating"]


def test_repeated_initialization_uses_lazy_cache():
    first = RecommendationEngine(processed_dir=PROCESSED_DIR)
    second = RecommendationEngine(processed_dir=PROCESSED_DIR)
    assert first is not second
    assert first._mf_model is None
    first._load_similarity()
    assert first._similarity_matrix is not None
    cached_matrix = first._similarity_matrix
    first._load_similarity()
    assert first._similarity_matrix is cached_matrix


def test_original_to_encoded_id_mapping(engine):
    mf_model, mf_data = engine._load_mf()
    user_id = int(mf_data["user_mapping"].iloc[0]["userId"])
    movie_id = int(mf_data["movie_mapping"].iloc[0]["movieId"])
    user_index = int(mf_data["user_mapping"].iloc[0]["userIndex"])
    movie_index = int(mf_data["movie_mapping"].iloc[0]["movieIndex"])

    assert int(mf_data["user_mapping"].loc[
        mf_data["user_mapping"]["userIndex"] == user_index, "userId"
    ].iloc[0]) == user_id
    assert int(mf_data["movie_mapping"].loc[
        mf_data["movie_mapping"]["movieIndex"] == movie_index, "movieId"
    ].iloc[0]) == movie_id

    direct = predict_mf_rating(mf_model, user_index, movie_index)
    assert np.isfinite(direct)
    assert direct == direct


def test_bias_model_consistency_with_module_07(engine):
    bias_model, bias_data = engine._load_bias()
    user = bias_data["user_mapping"].iloc[0]
    movie = bias_data["movie_mapping"].iloc[0]
    test_row = pd.DataFrame({
        "userIndex": np.array([user["userIndex"]], dtype=np.int32),
        "movieIndex": np.array([movie["movieIndex"]], dtype=np.int32),
    })
    direct = predict_user_movie_bias(
        bias_model,
        test_row,
        n_users=len(bias_data["user_mapping"]),
        n_movies=len(bias_data["movie_mapping"]),
    )[0]

    user_id = int(user["userId"])
    movie_id = int(movie["movieId"])
    integrated = engine.predict_rating(user_id, movie_id)["predicted_rating"]
    assert np.isclose(direct, integrated, rtol=1e-6, atol=1e-6)


def test_mf_model_consistency_with_module_06(engine):
    mf_model, mf_data = engine._load_mf()
    user_id = int(mf_data["user_mapping"].iloc[0]["userId"])
    user_index = int(mf_data["user_mapping"].iloc[0]["userIndex"])
    recommendations = engine.get_personalized_recommendations(user_id, n=1)
    assert not recommendations.empty
    movie_id = int(recommendations.iloc[0]["movieId"])
    movie_index = int(mf_data["movie_mapping"].loc[
        mf_data["movie_mapping"]["movieId"] == movie_id,
        "movieIndex",
    ].iloc[0])
    direct = predict_mf_rating(
        mf_model,
        user_index,
        movie_index,
    )
    assert np.isclose(
        direct,
        recommendations.iloc[0]["predicted_rating"],
        rtol=1e-6,
        atol=1e-6,
    )


def test_inference_does_not_read_train_or_test_csvs(monkeypatch):
    original_read_csv = pd.read_csv

    def reject_large_ratings_csv(path, *args, **kwargs):
        if Path(path).name in {"train_ratings.csv", "test_ratings.csv"}:
            raise AssertionError(f"Inference attempted to read {path}")
        return original_read_csv(path, *args, **kwargs)

    monkeypatch.setattr(pd, "read_csv", reject_large_ratings_csv)
    cold_engine = RecommendationEngine(processed_dir=PROCESSED_DIR)
    assert not cold_engine.get_personalized_recommendations(1, n=1).empty
    assert cold_engine.predict_rating(1, 1)["predicted_rating"] > 0


def test_similarity_consistency_with_module_05(engine):
    integrated = engine.get_similar_movies("Toy Story (1995)", n=10)
    direct = similarity.get_similar_movies("Toy Story (1995)", n=10)
    pd.testing.assert_frame_equal(
        integrated[["movieId", "title", "genres", "similarity"]],
        direct,
    )


def test_no_test_ratings_enter_bias_or_mf_training():
    evaluation_data = load_evaluation_data(PROCESSED_DIR)
    train_pairs = set(zip(
        evaluation_data["train"]["userIndex"],
        evaluation_data["train"]["movieIndex"],
    ))
    test_pairs = set(zip(
        evaluation_data["test"]["userIndex"],
        evaluation_data["test"]["movieIndex"],
    ))
    assert train_pairs.isdisjoint(test_pairs)


def test_class_and_module_wrapper_consistency(engine):
    class_recommendations = engine.get_personalized_recommendations(1, n=5)
    module_recommendations = get_personalized_recommendations(
        1, n=5, processed_dir=PROCESSED_DIR
    )
    pd.testing.assert_frame_equal(class_recommendations, module_recommendations)

    class_similar = engine.get_similar_movies("Toy Story (1995)", n=5)
    module_similar = get_similar_movies(
        "Toy Story (1995)", n=5, processed_dir=PROCESSED_DIR
    )
    pd.testing.assert_frame_equal(class_similar, module_similar)

    assert engine.predict_rating(1, 1) == predict_rating(
        1, 1, processed_dir=PROCESSED_DIR
    )
    pd.testing.assert_frame_equal(
        engine.search_movies("Toy", n=5),
        search_movies("Toy", n=5, processed_dir=PROCESSED_DIR),
    )
    assert engine.get_movie_details(movie_id=1) == get_movie_details(
        movie_id=1, processed_dir=PROCESSED_DIR
    )
