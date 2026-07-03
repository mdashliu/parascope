# Maggie Liu 
# Description: DataLoader will load the training/testing data from a CSV file and preprocesses data by removing whitespace.

import pandas as pd
import re

class DataLoader:
    def __init__(self, csv_path):
        self.csv_path = csv_path

    # load_data: creates a dataframe from the CSV read, then separates texts and labels from the Chatbot Message column and the Parasociality column
    # return: list of texts, list of labels
    def load_data(self):
        df = pd.read_csv(self.csv_path)
        texts = df["Chatbot Message"].astype(str).tolist()
        labels = df["Parasociality"].tolist()
        cleaned_texts = [self.clean_text(t) for t in texts]
        return cleaned_texts, labels
    
    # clean_text: removes unnecessary whitespace from text; punctuation and emojis retained for meaning
    # return: string of cleaned text
    def clean_text(self, text):
        text = text.strip()
        text = re.sub(r"\s+", " ", text) 
        return text
    
