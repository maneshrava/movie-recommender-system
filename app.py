from __future__ import annotations

import html
from pathlib import Path
from typing import Any, Iterable

import pandas as pd
import streamlit as st

from src.recommender import (
    RecommendationEngine,
    RecommenderModelError,
)


PROJECT_ROOT = Path(__file__).resolve().parent
PROCESSED_DIR = PROJECT_ROOT / "data" / "processed"
PAGE_NAMES = (
    "Discover",
    "For You",
    "Similar Movies",
    "Movie Details",
    "Rating Prediction",
    "Model Insights",
)

st.set_page_config(
    page_title="CineScope | Movie Discovery",
    page_icon="🎬",
    layout="wide",
    initial_sidebar_state="expanded",
)


@st.cache_resource(show_spinner=False)
def get_engine() -> RecommendationEngine:
    return RecommendationEngine(processed_dir=PROCESSED_DIR)


@st.cache_data(show_spinner=False)
def load_catalog(path: str) -> pd.DataFrame:
    movies = pd.read_csv(
        path,
        dtype={
            "movieId": "int32",
            "movieIndex": "int32",
            "rating_count": "int32",
            "title": "string",
            "genres": "string",
        },
    )
    required = {"movieId", "title", "genres", "rating_count"}
    if not required.issubset(movies.columns):
        raise ValueError("processed_movies.csv is missing required movie metadata.")
    return movies.drop_duplicates(subset=["movieId"]).copy()


def _safe(value: Any) -> str:
    if value is None or pd.isna(value):
        return "Not available"
    return html.escape(str(value))


def _genres(value: Any) -> list[str]:
    if value is None or pd.isna(value) or str(value).strip() in {"", "(no genres listed)"}:
        return []
    return [genre for genre in str(value).split("|") if genre]


def render_movie_card(movie: dict[str, Any], metric: str | None = None) -> None:
    genres = _genres(movie.get("genres"))
    genre_markup = "".join(
        f'<span class="genre-chip">{_safe(genre)}</span>'
        for genre in genres[:4]
    )
    metric_markup = ""
    if metric:
        metric_markup = f'<div class="card-metric">{_safe(metric)}</div>'
    count = movie.get("rating_count")
    count_markup = (
        f'<div class="card-meta">{int(count):,} ratings in dataset</div>'
        if count is not None and not pd.isna(count)
        else ""
    )
    st.markdown(
        f"""
        <article class="movie-card">
          <div class="card-topline"><span>FILM</span>{metric_markup}</div>
          <h3>{_safe(movie.get("title", "Untitled"))}</h3>
          <div class="genre-row">{genre_markup or '<span class="genre-muted">Genre unavailable</span>'}</div>
          {count_markup}
        </article>
        """,
        unsafe_allow_html=True,
    )


def render_cards(
    records: Iterable[dict[str, Any]],
    metric_key: str | None = None,
    metric_label: str | None = None,
) -> None:
    rows = list(records)
    if not rows:
        st.info("No movies to show for this selection.")
        return
    for offset in range(0, len(rows), 3):
        columns = st.columns(3, gap="medium")
        for column, movie in zip(columns, rows[offset:offset + 3]):
            metric = None
            if metric_key and movie.get(metric_key) is not None:
                value = movie[metric_key]
                if metric_key == "similarity":
                    metric = f"{float(value):.0%} similar"
                elif metric_key == "predicted_rating":
                    metric = f"{float(value):.2f} / 5 predicted"
                else:
                    metric = f"{metric_label or metric_key}: {value}"
            with column:
                render_movie_card(movie, metric)


def render_page_header(eyebrow: str, title: str, description: str) -> None:
    st.markdown(
        f"""
        <div class="page-heading">
          <div class="eyebrow">{_safe(eyebrow)}</div>
          <h1>{_safe(title)}</h1>
          <p>{_safe(description)}</p>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_error(error: Exception) -> None:
    if isinstance(error, RecommenderModelError):
        st.error(f"Recommendation models are unavailable: {error}")
    else:
        st.error(str(error))


def choose_movie(
    catalog: pd.DataFrame,
    query: str,
    key: str,
    label: str = "Choose a movie",
) -> pd.Series | None:
    if not query.strip():
        return None
    matches = catalog[
        catalog["title"].fillna("").str.casefold().str.contains(
            query.strip().casefold(),
            regex=False,
        )
    ].sort_values(["title", "movieId"], kind="stable").head(100)
    if matches.empty:
        st.info("No matching titles found. Try another search.")
        return None
    labels = {
        int(row.movieId): f"{row.title}  ·  ID {int(row.movieId)}"
        for row in matches.itertuples()
    }
    selected_id = st.selectbox(
        label,
        options=list(labels),
        format_func=lambda movie_id: labels[movie_id],
        key=key,
    )
    return matches.loc[matches["movieId"] == selected_id].iloc[0]


def discover_page(catalog: pd.DataFrame) -> None:
    st.markdown(
        """
        <section class="hero">
          <div class="hero-copy">
            <div class="eyebrow">YOUR NEXT GREAT FILM</div>
            <h1>Find the story<br>you’re in the mood for.</h1>
            <p>Explore a real MovieLens catalogue and discover films through recommendations shaped by viewer behavior.</p>
          </div>
          <div class="hero-note"><span class="hero-dot"></span> A thoughtful way to choose tonight</div>
        </section>
        """,
        unsafe_allow_html=True,
    )
    query_col, genre_col = st.columns([2, 1])
    with query_col:
        query = st.text_input(
            "Search the catalogue",
            placeholder="Try a title, e.g. The Grand Budapest Hotel",
            key="discover_query",
        )
    all_genres = sorted({
        genre
        for value in catalog["genres"].dropna()
        for genre in _genres(value)
    })
    with genre_col:
        selected_genre = st.selectbox(
            "Browse by genre",
            ["All genres", *all_genres],
            key="discover_genre",
        )

    matches = catalog.copy()
    if query.strip():
        matches = matches[
            matches["title"].fillna("").str.casefold().str.contains(
                query.strip().casefold(),
                regex=False,
            )
        ]
    if selected_genre != "All genres":
        matches = matches[
            matches["genres"].fillna("").str.contains(
                f"(?:^|\\|){selected_genre}(?:\\||$)",
                regex=True,
            )
        ]

    if query.strip() or selected_genre != "All genres":
        heading = "Search results" if query.strip() else f"{selected_genre} films"
        st.markdown(f'<h2 class="section-title">{_safe(heading)}</h2>', unsafe_allow_html=True)
        if matches.empty:
            st.info("No titles matched. Adjust your search or genre.")
            return
        matches = matches.sort_values(
            ["rating_count", "title"],
            ascending=[False, True],
            kind="stable",
        ).head(18)
    else:
        st.markdown(
            '<h2 class="section-title">Popular in the catalogue</h2>',
            unsafe_allow_html=True,
        )
        matches = catalog.sort_values(
            ["rating_count", "title"],
            ascending=[False, True],
            kind="stable",
        ).head(9)
        st.caption("Sorted by the number of ratings in the available dataset.")
    render_cards(matches.to_dict("records"))


def recommendations_page(engine: RecommendationEngine) -> None:
    render_page_header(
        "PERSONALIZED FOR YOU",
        "Your next favourites",
        "Recommendations are ranked by the existing matrix factorization model. Films you have already rated are excluded.",
    )
    with st.form("recommendations_form"):
        user_id = st.number_input(
            "MovieLens user ID",
            min_value=1,
            value=1,
            step=1,
            help="Enter a user ID present in the MovieLens user mapping.",
        )
        count = st.select_slider(
            "Number of recommendations",
            options=[5, 10, 15, 20],
            value=10,
        )
        submitted = st.form_submit_button("Find my films", type="primary")
    if submitted:
        with st.spinner("Finding films from your preference profile…"):
            try:
                st.session_state["recommendation_result"] = engine.get_personalized_recommendations(
                    int(user_id), n=int(count)
                )
                st.session_state["recommendation_user"] = int(user_id)
            except Exception as error:
                render_error(error)
                st.session_state.pop("recommendation_result", None)
    result = st.session_state.get("recommendation_result")
    if result is None:
        st.info("Enter a MovieLens user ID to see personalized recommendations.")
    elif result.empty:
        st.warning(
            f"No recommendations are available for user "
            f"{st.session_state.get('recommendation_user')}. Check that the ID exists."
        )
    else:
        st.caption(
            f"Source: {result.iloc[0]['source']} · "
            f"{len(result)} unseen films for user {st.session_state['recommendation_user']}"
        )
        render_cards(result.to_dict("records"), metric_key="predicted_rating")


def similar_movies_page(engine: RecommendationEngine, catalog: pd.DataFrame) -> None:
    render_page_header(
        "MORE LIKE THAT",
        "Find similar movies",
        "Choose a film to find its closest neighbors using item-based collaborative filtering.",
    )
    query = st.text_input(
        "Find a movie",
        placeholder="Search by title",
        key="similar_movie_query",
    )
    selected = choose_movie(catalog, query, "similar_movie_choice")
    if selected is None:
        st.info("Search for a title, then choose a movie to continue.")
        return
    if st.button("Show similar films", type="primary", key="similar_submit"):
        with st.spinner("Comparing movie rating patterns…"):
            try:
                result = engine.get_similar_movies(str(selected["title"]), n=10)
                st.session_state["similar_result"] = result
                st.session_state["similar_source_title"] = str(selected["title"])
            except Exception as error:
                render_error(error)
                st.session_state.pop("similar_result", None)
    result = st.session_state.get("similar_result")
    if result is not None:
        if result.empty:
            st.info("No similar movies are available for this title.")
        else:
            st.caption(
                f"Similar to {st.session_state.get('similar_source_title')} · "
                f"Source: {result.iloc[0]['source']}"
            )
            render_cards(result.to_dict("records"), metric_key="similarity")


def movie_details_page(engine: RecommendationEngine, catalog: pd.DataFrame) -> None:
    render_page_header(
        "MOVIE GUIDE",
        "Search & details",
        "Look up titles in the project catalogue and inspect available metadata.",
    )
    query = st.text_input(
        "Search movie titles",
        placeholder="Start typing a title",
        key="details_query",
    )
    selected = choose_movie(catalog, query, "details_movie_choice")
    if selected is None:
        st.info("Search for a movie title to view its details.")
        return
    try:
        details = engine.get_movie_details(movie_id=int(selected["movieId"]))
    except Exception as error:
        render_error(error)
        return

    st.markdown(f'<h2 class="detail-title">{_safe(details.get("title"))}</h2>', unsafe_allow_html=True)
    genres = _genres(details.get("genres"))
    st.markdown(
        "".join(f'<span class="genre-chip">{_safe(genre)}</span>' for genre in genres)
        or '<span class="genre-muted">Genres unavailable</span>',
        unsafe_allow_html=True,
    )
    info_columns = st.columns(3)
    info_columns[0].metric("MovieLens ID", details.get("movieId", "—"))
    info_columns[1].metric(
        "Ratings in dataset",
        f"{int(details['rating_count']):,}"
        if details.get("rating_count") is not None
        else "—",
    )
    if details.get("mean_rating") is not None:
        info_columns[2].metric(
            "Dataset mean rating",
            f"{float(details['mean_rating']):.2f} / 5",
        )
    else:
        info_columns[2].metric("Dataset mean rating", "Not available")
    if details.get("has_ratings") is False:
        st.caption("This catalogue entry has no available rating history.")


def rating_prediction_page(engine: RecommendationEngine, catalog: pd.DataFrame) -> None:
    render_page_header(
        "RATING ESTIMATE",
        "What might they rate it?",
        "Estimate a user/movie rating with the regularized user-movie bias model.",
    )
    query = st.text_input(
        "Search for a movie",
        placeholder="Type a title",
        key="prediction_movie_query",
    )
    selected = choose_movie(catalog, query, "prediction_movie_choice")
    with st.form("prediction_form"):
        user_id = st.number_input(
            "MovieLens user ID",
            min_value=1,
            value=1,
            step=1,
            key="prediction_user",
        )
        submitted = st.form_submit_button("Predict rating", type="primary")
    if submitted:
        if selected is None:
            st.warning("Choose a movie before requesting a prediction.")
        else:
            with st.spinner("Estimating a rating…"):
                try:
                    result = engine.predict_rating(
                        int(user_id), int(selected["movieId"])
                    )
                    st.session_state["rating_prediction"] = result
                    st.session_state["rating_movie_title"] = str(selected["title"])
                except Exception as error:
                    render_error(error)
                    st.session_state.pop("rating_prediction", None)
    result = st.session_state.get("rating_prediction")
    if result:
        st.markdown(
            f"""
            <div class="prediction-panel">
              <div class="eyebrow">PREDICTED RATING</div>
              <div class="prediction-value">{float(result['predicted_rating']):.2f}<span> / 5</span></div>
              <div class="prediction-title">{_safe(st.session_state.get('rating_movie_title'))}</div>
            </div>
            """,
            unsafe_allow_html=True,
        )
        st.caption(
            "This is a model estimate, not an actual rating submitted by this user. "
            f"Model: {result['model']}."
        )
        if not result["known_user"]:
            st.warning("This user ID is not in the training mapping; the estimate uses available movie/global bias.")
        if not result["known_movie"]:
            st.warning("This movie ID is not in the rating mapping; the estimate uses available user/global bias.")


def model_insights_page() -> None:
    render_page_header(
        "UNDER THE HOOD",
        "Models & measured results",
        "Each approach has a distinct role. Rating prediction metrics are not a measure of recommendation ranking quality.",
    )
    st.markdown(
        """
        <div class="approach-grid">
          <div class="approach-card"><div class="eyebrow">DISCOVERY</div><h3>Matrix factorization</h3><p>Ranks unseen movies for personalized recommendations from learned user and movie factors.</p></div>
          <div class="approach-card"><div class="eyebrow">SIMILARITY</div><h3>Item-based filtering</h3><p>Finds movies with similar user-rating patterns using cosine similarity.</p></div>
          <div class="approach-card"><div class="eyebrow">RATING ESTIMATE</div><h3>User-movie bias</h3><p>Predicts explicit ratings using the global mean with regularized user and movie biases.</p></div>
        </div>
        """,
        unsafe_allow_html=True,
    )
    st.markdown('<h2 class="section-title">Held-out rating prediction</h2>', unsafe_allow_html=True)
    st.caption(
        "Module 07 test-set results. Lower is better. These metrics evaluate rating prediction only."
    )
    comparison = pd.DataFrame(
        [
            {"Model": "Regularized user-movie bias", "RMSE": 0.859414, "MAE": 0.660122},
            {"Model": "Matrix factorization", "RMSE": 1.042148, "MAE": 0.832434},
            {"Model": "Global average baseline", "RMSE": 1.052446, "MAE": 0.841110},
        ]
    )
    comparison.insert(0, "Held-out leader", ["Best RMSE & MAE", "", ""])
    st.dataframe(
        comparison,
        width="stretch",
        hide_index=True,
        column_config={
            "RMSE": st.column_config.NumberColumn(format="%.6f"),
            "MAE": st.column_config.NumberColumn(format="%.6f"),
        },
    )
    st.success(
        "The regularized User-Movie Bias model achieved the lowest held-out RMSE "
        "(0.859414) and MAE (0.660122). This indicates stronger rating prediction "
        "on that test set; it does not establish superior recommendation ranking quality."
    )
    st.caption(
        "Results are displayed from the saved Module 07 notebook evaluation. "
        "No models are retrained by the application."
    )


def apply_styles() -> None:
    st.markdown(
        """
        <style>
        :root { color-scheme: dark; }
        html, body, [class*="css"] { font-family: "Segoe UI", Arial, sans-serif; }
        .stApp { background: #0b0d12; color: #eef0f4; }
        [data-testid="stHeader"] { background: rgba(11,13,18,.92); }
        [data-testid="stSidebar"] { background: #10131a; border-right: 1px solid #252a35; }
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p { color: #9da4b2; }
        [data-testid="stSidebar"] label { color: #d7dbe3; }
        h1, h2, h3 { font-family: "Segoe UI", Arial, sans-serif !important; color: #f5f6f8; letter-spacing: -.035em; }
        .brand { font: 800 20px "Segoe UI", Arial, sans-serif; letter-spacing: -.05em; color: #f4f4f5; }
        .brand span { color: #e9b86d; }
        .sidebar-caption { color:#7f8795; font-size:12px; margin:4px 0 25px; }
        .hero { border:1px solid #292e39; border-radius:24px; padding:54px 58px 40px; margin: 8px 0 34px; min-height:280px; background:radial-gradient(ellipse at 82% 20%,rgba(190,131,64,.18),transparent 40%),linear-gradient(125deg,#171b24,#10131a 62%,#211b17); display:flex; flex-direction:column; justify-content:space-between; }
        .hero h1 { font-size:clamp(38px,5vw,62px); line-height:1.04; margin:10px 0 14px; }
        .hero p { color:#b3b8c2; max-width:540px; font-size:16px; line-height:1.65; }
        .eyebrow { color:#e4b46c; letter-spacing:.16em; font-size:10px; font-weight:700; }
        .hero-note { color:#aeb3be; font-size:12px; margin-top:28px; }
        .hero-dot { display:inline-block; width:7px; height:7px; background:#e4b46c; border-radius:100%; margin-right:8px; box-shadow:0 0 12px #e4b46c; }
        .page-heading { padding:18px 0 20px; }
        .page-heading h1 { margin:8px 0 6px; font-size:40px; }
        .page-heading p { max-width:720px; color:#9da4b2; font-size:15px; }
        .section-title { font-size:21px; margin:26px 0 16px; }
        .movie-card { background:#141820; border:1px solid #292e39; border-radius:16px; padding:20px; min-height:164px; margin:0 0 16px; transition:transform .18s ease,border-color .18s ease,background .18s ease; }
        .movie-card:hover { transform:translateY(-3px); border-color:#806744; background:#181d26; }
        .card-topline { min-height:20px; display:flex; align-items:center; justify-content:space-between; color:#777f8e; font-size:9px; font-weight:700; letter-spacing:.15em; }
        .card-metric { color:#e4b46c; font-size:11px; letter-spacing:0; }
        .movie-card h3 { font-size:16px; line-height:1.35; margin:15px 0 12px; min-height:42px; letter-spacing:-.02em; }
        .genre-row { display:flex; gap:5px; flex-wrap:wrap; }
        .genre-chip { display:inline-block; color:#c0c5ce; background:#222733; border:1px solid #303644; border-radius:20px; padding:4px 9px; font-size:10px; margin:0 4px 4px 0; }
        .genre-muted { color:#777f8e; font-size:12px; }
        .card-meta { margin-top:13px; font-size:10px; color:#727b8a; }
        .detail-title { font-size:29px; margin:28px 0 12px; }
        .prediction-panel, .approach-card { background:#141820; border:1px solid #292e39; border-radius:18px; padding:24px; margin-top:18px; }
        .prediction-value { font:800 48px "Segoe UI", Arial, sans-serif; color:#f1c47b; padding:12px 0 2px; }
        .prediction-value span { font-size:19px; color:#9da4b2; }
        .prediction-title { color:#c7cbd3; }
        .approach-grid { display:grid; grid-template-columns:repeat(3,minmax(0,1fr)); gap:14px; margin:22px 0; }
        .approach-card { margin:0; }
        .approach-card h3 { font-size:17px; margin:12px 0 8px; }
        .approach-card p { color:#9da4b2; font-size:13px; line-height:1.6; margin-bottom:0; }
        [data-testid="stMetric"] { background:#141820; border:1px solid #292e39; border-radius:14px; padding:14px 18px; }
        [data-testid="stMetricValue"] { color:#f0c47b; }
        div.stButton > button[kind="primary"], div.stFormSubmitButton > button[kind="primary"] { background:#dcae68; color:#17130d; border:0; font-weight:700; border-radius:10px; }
        div.stButton > button[kind="primary"]:hover, div.stFormSubmitButton > button[kind="primary"]:hover { background:#edc27f; color:#17130d; }
        [data-baseweb="input"], [data-baseweb="select"] > div { background:#151922; border-color:#343a47; }
        [data-testid="stCaptionContainer"] { color:#828a98; }
        @media (max-width:760px) { .hero {padding:32px 26px; min-height:250px;} .hero h1 {font-size:38px;} .approach-grid {grid-template-columns:1fr;} .page-heading h1 {font-size:32px;} }
        </style>
        """,
        unsafe_allow_html=True,
    )


def main() -> None:
    apply_styles()
    try:
        catalog = load_catalog(str(PROCESSED_DIR / "processed_movies.csv"))
    except (OSError, pd.errors.ParserError, ValueError) as error:
        st.error(f"The movie catalogue could not be loaded: {error}")
        st.stop()

    with st.sidebar:
        st.markdown('<div class="brand">Cine<span>Scope</span></div>', unsafe_allow_html=True)
        st.markdown(
            '<div class="sidebar-caption">MOVIE DISCOVERY, WITH A LITTLE SCIENCE</div>',
            unsafe_allow_html=True,
        )
        page = st.radio(
            "Explore",
            PAGE_NAMES,
            label_visibility="collapsed",
            key="active_page",
        )
        st.markdown("---")
        st.caption(f"{len(catalog):,} movies in the available catalogue")
        st.caption("MovieLens data · Local recommendation models")

    st.markdown(
        '<div class="top-rule"></div>',
        unsafe_allow_html=True,
    )

    if page == "Discover":
        discover_page(catalog)
    elif page == "For You":
        recommendations_page(get_engine())
    elif page == "Similar Movies":
        similar_movies_page(get_engine(), catalog)
    elif page == "Movie Details":
        movie_details_page(get_engine(), catalog)
    elif page == "Rating Prediction":
        rating_prediction_page(get_engine(), catalog)
    elif page == "Model Insights":
        model_insights_page()


if __name__ == "__main__":
    main()