import pandas as pd
from sentence_transformers import SentenceTransformer
import os
import torch
import numpy as np

def generate_embeddings(df, model_name='all-MiniLM-L6-v2'):
    """
    Generates sentence embeddings for movie overviews using a pre-trained model.
    """
    try:
        # Load a pre-trained sentence transformer model
        print(f"Loading Sentence Transformer model: {model_name}...")
        model = SentenceTransformer(model_name)
        print("Model loaded successfully.")

        # Get the 'Overview' texts from the DataFrame
        texts = df['Overview'].tolist()

        # Generate embeddings
        print("Generating embeddings...")
        embeddings = model.encode(texts, convert_to_tensor=True, show_progress_bar=True)
        print("Embeddings generated.")

        return embeddings.cpu().numpy() # Return as a numpy array
    
    except Exception as e:
        print(f"An error occurred during embedding generation: {e}")
        return None

def save_embeddings(embeddings, file_path):
    """
    Saves the generated embeddings to a file.
    """
    if embeddings is not None:
        np.save(file_path, embeddings)
        print(f"Embeddings successfully saved to {file_path}")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    
    # Path to the cleaned data
    cleaned_data_path = os.path.join(current_dir, '..', 'data', 'processed', 'cleaned_movies.csv')
    
    # Load the cleaned data
    if os.path.exists(cleaned_data_path):
        cleaned_df = pd.read_csv(cleaned_data_path)
        print(f"Cleaned data loaded. Number of rows: {len(cleaned_df)}")
        
        # Generate embeddings from the 'Overview' column
        movie_embeddings = generate_embeddings(cleaned_df)

        if movie_embeddings is not None:
            # Define the output path for the embeddings
            embeddings_path = os.path.join(current_dir, '..', 'models', 'movie_embeddings.npy')
            save_embeddings(movie_embeddings, embeddings_path)
            
            # Save the DataFrame with movie titles for later use
            cleaned_df.to_csv(os.path.join(current_dir, '..', 'data', 'processed', 'final_movie_data.csv'), index=False)
            
            print("\nEmbedding process complete. Ready for the next step!")
    else:
        print(f"Error: The cleaned data file was not found at {cleaned_data_path}.")