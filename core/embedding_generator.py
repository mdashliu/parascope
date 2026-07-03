# Maggie Liu
# Description: EmbeddingGenerator converts the text field of the dataset into vector embeddings.

from sentence_transformers import SentenceTransformer
import numpy as np
class EmbeddingGenerator:
    def __init__(self, model_name="all-mpnet-base-v2"): # model all-mpnet-base-v2 chosen to balance speed and accuracy
        self.model = SentenceTransformer(model_name)

    # encode: converts the list of messages collected from the CSV into vector embeddings
    # parameters: texts = list of textual chatbot messsages from CSV
    # return: numpy array of embeddings
    def encode(self, texts):
        return np.array(self.model.encode(texts))