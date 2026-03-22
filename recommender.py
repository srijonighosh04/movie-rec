import pandas as pd
from sklearn.feature_extraction.text import TfidfVectorizer
from sklearn.metrics.pairwise import cosine_similarity
import requests
import zipfile
import io
import os

def download_and_extract_data(url="https://files.grouplens.org/datasets/movielens/ml-latest-small.zip", extract_to="data"):
    if not os.path.exists(extract_to):
        os.makedirs(extract_to)
    
    # Check if files already exist
    movies_path = os.path.join(extract_to, "ml-latest-small", "movies.csv")
    tags_path = os.path.join(extract_to, "ml-latest-small", "tags.csv")
    if os.path.exists(movies_path) and os.path.exists(tags_path):
        print("Data already downloaded.")
        return movies_path, tags_path

    print("Downloading MovieLens dataset...")
    response = requests.get(url)
    print("Extracting dataset...")
    with zipfile.ZipFile(io.BytesIO(response.content)) as z:
        z.extractall(extract_to)
    print("Dataset extracted to data/ml-latest-small/")
    return movies_path, tags_path

def build_recommender(movies_path, tags_path):
    print("Loading data...")
    movies = pd.read_csv(movies_path)
    tags = pd.read_csv(tags_path)
    
    # Preprocess genres: replace '|' with ' '
    movies['genres'] = movies['genres'].str.replace('|', ' ', regex=False)
    
    # Group tags by movie
    tags_grouped = tags.groupby('movieId')['tag'].apply(lambda x: ' '.join(x.astype(str))).reset_index()
    
    # Merge movies and tags
    movies_merged = pd.merge(movies, tags_grouped, on='movieId', how='left')
    movies_merged['tag'] = movies_merged['tag'].fillna('')
    
    # Combine genres and tags into a single 'content' feature
    movies_merged['content'] = movies_merged['genres'] + ' ' + movies_merged['tag']
    
    print("Vectorizing text content with TF-IDF...")
    tfidf = TfidfVectorizer(stop_words='english')
    tfidf_matrix = tfidf.fit_transform(movies_merged['content'])
    
    print("Calculating cosine similarity matrix...")
    cosine_sim = cosine_similarity(tfidf_matrix, tfidf_matrix)
    
    return movies_merged, cosine_sim

def recommend_movies(title, movies_merged, cosine_sim, top_n=5):
    # Prepare title for case-insensitive search
    movies_merged['title_lower'] = movies_merged['title'].str.lower()
    search_title = title.lower()
    
    # Find indices where title contains the search string
    idx_matches = movies_merged[movies_merged['title_lower'].str.contains(search_title, na=False, regex=False)].index
    if len(idx_matches) == 0:
        return f"Movie containing '{title}' not found in the dataset."
    
    # Use the first match
    idx = idx_matches[0]
    matched_title = movies_merged.iloc[idx]['title']
    print(f"Generating recommendations for: {matched_title}")
    
    # Get pairwise similarity scores for the chosen movie
    sim_scores = list(enumerate(cosine_sim[idx]))
    
    # Sort movies based on similarity scores
    sim_scores = sorted(sim_scores, key=lambda x: x[1], reverse=True)
    
    # Get the top_n most similar movies (ignoring the movie itself which will have similarity of 1)
    sim_scores = sim_scores[1:top_n+1]
    
    # Determine the actual indices of these movies in the dataframe
    movie_indices = [i[0] for i in sim_scores]
    
    # Return the titles and genres of top recommendations
    return movies_merged[['title', 'genres']].iloc[movie_indices]

if __name__ == "__main__":
    movies_path, tags_path = download_and_extract_data()
    movies_merged, cosine_sim = build_recommender(movies_path, tags_path)
    
    print("\n" + "="*50)
    print("Testing recommendations for 'Toy Story'")
    print(recommend_movies("Toy Story", movies_merged, cosine_sim))
    
    print("\n" + "="*50)
    print("Testing recommendations for 'Matrix'")
    print(recommend_movies("Matrix", movies_merged, cosine_sim))
    
    print("\n" + "="*50)
    print("Testing recommendations for 'Pulp Fiction'")
    print(recommend_movies("Pulp Fiction", movies_merged, cosine_sim))
