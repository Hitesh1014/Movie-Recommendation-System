
import streamlit as st
import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity

st.set_page_config(
    page_title="Movie Recommendation System",
    page_icon="🎬",
    layout="wide"
)

st.title("🎬 Movie Recommendation System")
st.write("Find movies similar to your favourite movie!")

@st.cache_data
def load_data():
    movies = pd.read_csv("movies.csv")

    movies = movies.dropna(subset=["title", "genres"])

    movies["title"] = movies["title"].astype(str)
    movies["genres"] = movies["genres"].astype(str)

    return movies.reset_index(drop=True)


try:
    movies = load_data()

    if movies.empty:
        st.error("No movies found in the dataset!")
        st.stop()

    st.success(f"Loaded {len(movies)} movies successfully!")

    tfidf = TfidfVectorizer(
        token_pattern=r'(?u)\b[\w-]+\b'
    )

    movie_matrix = tfidf.fit_transform(movies["genres"])

    selected_movie = st.selectbox(
        "🎥 Select your favourite movie:",
        movies["title"].tolist()
    )

    if st.button("🍿 Recommend Movies"):

        movie_index = movies[
            movies["title"] == selected_movie
        ].index[0]

        similarity = cosine_similarity(
            movie_matrix[movie_index],
            movie_matrix
        ).flatten()

        similar_indices = similarity.argsort()[::-1]

        st.subheader("🎬 Recommended Movies")

        count = 0

        for index in similar_indices:

            if index == movie_index:
                continue

            movie = movies.iloc[index]

            st.markdown(f"### 🍿 {movie['title']}")
            st.write("Genre:", movie["genres"])
            st.divider()

            count += 1

            if count == 5:
                break

        if count == 0:
            st.warning("No similar movies found!")

except FileNotFoundError:
    st.error("movies.csv not found! Check your project folder.")

except Exception as e:
    st.error(f"Error: {e}")
