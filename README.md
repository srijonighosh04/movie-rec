# Movie Recommendation Engine

A content-based filtering Movie Recommendation Engine built with Python, using **TF-IDF vectorization** and **Cosine Similarity** to suggest movies based on their genres and user-submitted tags. It automatically fetches and uses the popular **MovieLens Small Dataset** from GroupLens.

---

## 🚀 Features

*   **Automated Data Pipeline**: Automatically downloads and extracts the MovieLens dataset (`ml-latest-small.zip`) if it is not already present.
*   **Content-Based Filtering**: Merges movie genres and user tags into a single text document per movie.
*   **TF-IDF Vectorization**: Uses `scikit-learn`'s `TfidfVectorizer` to convert textual movie content descriptions into numerical vector representations.
*   **Cosine Similarity Matching**: Computes similarity scores between all movies to find and recommend the most similar movies to a given title.

---

## 📁 Project Structure

```text
movie-recommendation/
│
├── data/                      # Contains downloaded MovieLens datasets
│   └── ml-latest-small/
│       ├── movies.csv         # Movies metadata (ID, title, genres)
│       └── tags.csv           # User tags for movies
│
├── recommender.py             # Main recommender script
├── requirements.txt           # Project dependencies
└── README.md                  # Project documentation
```

---

## 🛠️ Setup & Installation

### 1. Clone or Open the Repository
Navigate to the project directory:
```bash
cd movie-recommendation
```

### 2. Create and Activate a Virtual Environment
It is recommended to run the project in a virtual environment to manage dependencies:

*   **Windows**:
    ```powershell
    python -m venv venv
    .\venv\Scripts\activate
    ```
*   **macOS / Linux**:
    ```bash
    python -m venv venv
    source venv/bin/activate
    ```

### 3. Install Dependencies
Install the required packages using `requirements.txt`:
```bash
pip install -r requirements.txt
```

---

## 💻 Usage

Run the recommender system directly:
```bash
python recommender.py
```

Upon execution, the script will:
1. Check for the dataset in `data/`. If missing, it will automatically download and extract it.
2. Load and merge `movies.csv` and `tags.csv`.
3. Compute the TF-IDF representation and similarity scores.
4. Print recommendations for sample movies (e.g., *Toy Story*, *Matrix*, *Pulp Fiction*).

### Example Output

```text
Downloading MovieLens dataset...
Extracting dataset...
Dataset extracted to data/ml-latest-small/
Loading data...
Vectorizing text content with TF-IDF...
Calculating cosine similarity matrix...

==================================================
Testing recommendations for 'Toy Story'
Generating recommendations for: Toy Story (1995)
                                           title                      genres
2355                        Toy Story 2 (1999)  Adventure Animation Children
3194                        Bug's Life, A (1998)  Adventure Animation Children
7355                        Toy Story 3 (2010)  Adventure Animation Children
1706                           Antz (1998)  Adventure Animation Children
6194  Wild, The (2006)  Adventure Animation Children
```

---

## 🧠 How it Works

1. **Data Combination**: The engine groups all user tags for each movie and merges them with the movie's genre details into a single text representation (e.g., `Adventure Animation Children fun pixar family`).
2. **Vector Space Model**: The merged text content is transformed into TF-IDF vectors, filtering out common English stop words.
3. **Similarity Metric**: Cosine similarity is calculated between all vector representations, returning a value between `0` (completely different) and `1` (identical).
4. **Query & Retrieval**: When searching for a movie title:
   - The engine performs a case-insensitive search to locate the movie in the dataset.
   - It retrieves the row index and sorts all other movies based on their cosine similarity scores in descending order.
   - The top $N$ closest movies are returned to the user.
