import os
import faiss
import numpy as np
import pandas as pd
from dotenv import load_dotenv

from langchain.prompts import PromptTemplate
from langchain.chains import RetrievalQA
from langchain_community.vectorstores import FAISS
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.llms import CTransformers

# Load environment variables from a .env file
load_dotenv()

def initialize_llm_and_vector_store():
    """
    Initializes the LLM, loads the FAISS index, and sets up the vector store.
    """
    try:
        # Initialize a local LLM using ctransformers
        # Make sure the 'llama-2-7b-chat.Q4_K_M.gguf' file is in your project's root directory
        llm = CTransformers(model="llama-2-7b-chat.Q4_K_M.gguf",
                            model_file="llama-2-7b-chat.Q4_K_M.gguf",
                            config={'max_new_tokens': 256, 'temperature': 0.1})

        # Initialize the embedding model
        # HuggingFaceEmbeddings will download the model to your local machine
        embeddings_model = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")

        # Load embeddings and movie data
        current_dir = os.path.dirname(os.path.abspath(__file__))
        embeddings_path = os.path.join(current_dir, '..', 'models', 'movie_embeddings.npy')
        df_path = os.path.join(current_dir, '..', 'data', 'processed', 'final_movie_data.csv')

        # Check if the required files exist
        if not os.path.exists(embeddings_path) or not os.path.exists(df_path):
            raise FileNotFoundError(f"Required files not found. Ensure '{embeddings_path}' and '{df_path}' exist.")

        movie_embeddings = np.load(embeddings_path)
        movie_df = pd.read_csv(df_path)
        
        # Create a LangChain FAISS vector store instance from texts
        texts = movie_df['Overview'].tolist()
        vector_store = FAISS.from_texts(texts, embeddings_model)
        
        return llm, vector_store, movie_df
    
    except Exception as e:
        print(f"Error during initialization: {e}")
        return None, None, None

def setup_rag_chain(llm, vector_store):
    """
    Sets up the RAG chain with a custom prompt.
    """
    prompt_template = """
    You are a helpful movie assistant. Use the following movie overview to answer the question.
    Context: {context}
    Question: {question}
    Answer:
    """
    
    prompt = PromptTemplate(template=prompt_template, input_variables=["context", "question"])
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=vector_store.as_retriever(),
        return_source_documents=True,
        chain_type_kwargs={"prompt": prompt}
    )
    
    return qa_chain

if __name__ == "__main__":
    llm, vector_store, movie_df = initialize_llm_and_vector_store()
    
    if llm and vector_store:
        qa_chain = setup_rag_chain(llm, vector_store)
        
        print("Movie recommendation chatbot is ready. Type 'exit' to quit.")
        
        while True:
            user_input = input("\nAsk a question about a movie: ")
            if user_input.lower() == 'exit':
                break
            
            response = qa_chain.invoke({"query": user_input})
            print("\n" + response['result'])
            print("-" * 20)
            print("Source Documents:")
            
            for doc in response['source_documents']:
                try:
                    source_movie_title = movie_df[movie_df['Overview'] == doc.page_content]['Series_Title'].values[0]
                    print(f"  - {source_movie_title}")
                except IndexError:
                    print(f"  - Source document not found in the original DataFrame.")