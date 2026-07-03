# Maggie Liu
# Description: InferenceDriver is the main class for user input, where the user can enter a sentence of chatbot dialogue and 
# receive an output indicating whether that dialogue is parasocial or not parasocial, as well as a probability of parasociality.
# First, it loads the trained model saved by Classifier.
# Then, it prompts the user for text input.
# Then, it converts the user input from text to embedding with EmbeddingGenerator.
# Finally, it outputs the prediction of parasocial/not parasocial and the probability of being parasocial.

from core.embedding_generator import EmbeddingGenerator
from core.classifier import Classifier

def main():
    # creates embedder and classifier; loads saved (tuned) model 
    embedder = EmbeddingGenerator()
    classifier = Classifier()
    classifier.load("parasocial_model.pkl")

    # allows for user to input chatbot messages
    while True:
        text = input("Enter chatbot response (or 'quit'): ")
        if text.lower() == "quit":
            break
        
        # converts user input to embeddings
        embedding = embedder.encode([text])

        # predicts true/false for given user input
        prediction = classifier.predict(embedding)[0]

        # calculates probability (parasocial, not parasocial) for given user input
        probability = classifier.predict_proba(embedding)[0][1]

        print(f"Parasocial: {prediction} | Probability: {probability:.2f}")

if __name__ == "__main__":
    main()