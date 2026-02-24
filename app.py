import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from sklearn.neighbors import NearestNeighbors
import difflib

# -------------------------------
# Load Dataset
# -------------------------------
data = pd.read_csv("movies.csv")
data.columns = data.columns.str.strip()
data['TITLE_lower'] = data['TITLE'].str.lower()

# -------------------------------
# Prepare ML Model
# -------------------------------
X = data[['GENRE', 'RATING', 'BUDGET(CRORE)']]
model = NearestNeighbors(n_neighbors=4)
model.fit(X)

# -------------------------------
# Page Title
# -------------------------------
st.title("🎬 Movie Recommendation System")

# -------------------------------
# Movie Recommendation Section
# -------------------------------
st.header("Get Movie Recommendation")

movie_name = st.text_input("Enter Movie Name")

if st.button("Recommend Movies"):

    if movie_name.strip() == "":
        st.warning("Please enter a movie name.")
    
    else:
        movie_name = movie_name.strip().lower()

        if movie_name in data['TITLE_lower'].values:
            movie_index = data[data['TITLE_lower'] == movie_name].index[0]
        else:
            closest_match = difflib.get_close_matches(movie_name, data['TITLE_lower'], n=1)
            if closest_match:
                st.info(f"Movie not found. Did you mean: {closest_match[0].title()} ?")
                movie_index = data[data['TITLE_lower'] == closest_match[0]].index[0]
            else:
                st.error("Movie not found and no similar title found.")
                st.stop()

        movie_features = X.iloc[movie_index].values.reshape(1, -1)
        input_df = pd.DataFrame(movie_features, columns=X.columns)

        distances, indices = model.kneighbors(input_df)

        st.subheader("Recommended Movies:")

        recommended_titles = []
        recommended_ratings = []

        for i in indices[0][1:]:
            title = data.iloc[i]['TITLE']
            rating = data.iloc[i]['RATING']

            recommended_titles.append(title)
            recommended_ratings.append(rating)

            st.write(f"🎥 {title} (Rating: {rating})")

        # Graph for Recommended Movies
        st.subheader("Ratings of Recommended Movies")

        fig1 = plt.figure()
        plt.bar(recommended_titles, recommended_ratings)
        plt.xticks(rotation=45)
        plt.xlabel("Recommended Movies")
        plt.ylabel("Rating")
        plt.title("Recommended Movies Ratings")
        plt.tight_layout()

        st.pyplot(fig1)


# -------------------------------
# Top 10 Highest Rated Movies
# -------------------------------
st.header("Top 10 Highest Rated Movies")

if st.button("Show Top 10 Movies"):

    top_movies = data.sort_values(by='RATING', ascending=False).head(10)

    fig2 = plt.figure()
    plt.bar(top_movies['TITLE'], top_movies['RATING'])
    plt.xticks(rotation=45)
    plt.xlabel("Movies")
    plt.ylabel("Rating")
    plt.title("Top 10 Highest Rated Movies")
    plt.tight_layout()

    st.pyplot(fig2)