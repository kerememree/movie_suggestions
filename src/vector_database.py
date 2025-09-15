import numpy as np
import faiss
import os
import pandas as pd

def create_faiss_index(embeddings):
    """
    Creates a FAISS index from the given embeddings.
    """
    dimension = embeddings.shape[1]
    # We use an IndexFlatL2 for L2 (Euclidean) distance similarity search
    index = faiss.IndexFlatL2(dimension)
    index.add(embeddings)
    print(f"FAISS index created with {index.ntotal} embeddings.")
    return index

def find_similar_movies(index, embeddings, movie_title, df, k=5):
    """
    Finds the 'k' most similar movies to a given movie title.
    """
    # 1. Find the index of the movie title in the DataFrame
    if movie_title not in df['Series_Title'].values:
        print(f"Movie '{movie_title}' not found in the dataset.")
        return None, None
    
    movie_index = df[df['Series_Title'] == movie_title].index[0]
    query_vector = embeddings[movie_index:movie_index+1]
    
    # 2. Search the FAISS index for the k nearest neighbors
    distances, indices = index.search(query_vector, k+1) # k+1 because the movie itself will be the closest
    
    # 3. Get the titles of the similar movies
    similar_movie_titles = df.iloc[indices[0]]['Series_Title'].tolist()
    
    # 4. Filter out the movie itself and return the results
    similar_movies = [title for title in similar_movie_titles if title != movie_title]
    return similar_movies, distances[0]

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))

    # Load the embeddings and the cleaned movie data
    embeddings_path = os.path.join(current_dir, '..', 'models', 'movie_embeddings.npy')
    df_path = os.path.join(current_dir, '..', 'data', 'processed', 'final_movie_data.csv')

    if os.path.exists(embeddings_path) and os.path.exists(df_path):
        movie_embeddings = np.load(embeddings_path)
        movie_df = pd.read_csv(df_path)

        # Create the FAISS index
        faiss_index = create_faiss_index(movie_embeddings)
        
        # Now, we can search for similar movies
        # Try a movie from your dataset, e.g., 'The Dark Knight' or 'Inception'
        movie_to_search = 'The Dark Knight' 
        
        similar_movies, distances = find_similar_movies(faiss_index, movie_embeddings, movie_to_search, movie_df, k=5)

        if similar_movies:
            print(f"\nMovies similar to '{movie_to_search}':")
            for i, title in enumerate(similar_movies):
                print(f"{i+1}. {title} (Distance: {distances[i+1]:.4f})")
    else:
        print(f"Error: Required files not found. Make sure 'movie_embeddings.npy' and 'final_movie_data.csv' exist.")