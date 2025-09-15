import pandas as pd
import os

def load_and_clean_data(file_path):
    """
    Loads a CSV file, performs basic cleaning, and returns a DataFrame with selected columns.
    """
    try:
        # Load the CSV file into a pandas DataFrame
        df = pd.read_csv(file_path)
        print(f"Dataset successfully loaded. First 5 rows:\n{df.head()}")

        # Check for missing values in the dataset
        print("\nMissing values in the dataset:")
        print(df.isnull().sum())
        
        # Select the 'Series_Title' and 'Overview' columns
        if 'Series_Title' in df.columns and 'Overview' in df.columns:
            # Drop rows where 'Series_Title' or 'Overview' is missing
            df = df[['Series_Title', 'Overview']].dropna().reset_index(drop=True)
            
            # Optional: Drop duplicates to ensure unique movie entries
            df.drop_duplicates(subset=['Series_Title'], keep='first', inplace=True)
            
            print(f"\nDataset size after cleaning: {df.shape[0]} rows")
            return df
        else:
            print("Required columns ('Series_Title', 'Overview') not found in the dataset.")
            return None
    except FileNotFoundError:
        print(f"Error: The file '{file_path}' was not found. Please check the file name and path.")
        return None

def save_cleaned_data(df, output_path):
    """
    Saves the cleaned DataFrame to a specified path.
    """
    if df is not None:
        df.to_csv(output_path, index=False)
        print(f"\nCleaned data saved to: {output_path}")

if __name__ == "__main__":
    current_dir = os.path.dirname(os.path.abspath(__file__))
    file_name = "imdb_top_1000.csv"  # Dosyanızın adını doğru girdiğinizden emin olun.
    file_path = os.path.join(current_dir, '..', 'data', 'raw', file_name)

    movie_reviews = load_and_clean_data(file_path)

    if movie_reviews is not None:
        # Define the output path for the cleaned data
        output_file_path = os.path.join(current_dir, '..', 'data', 'processed', 'cleaned_movies.csv')
        save_cleaned_data(movie_reviews, output_file_path)