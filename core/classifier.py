# Maggie Liu
# Description: Classifier trains the base model on the dataset; it includes function for training and outputting results from the model, as well as saving 
# and loading the trained model. 

from sklearn.linear_model import LogisticRegression
import joblib

class Classifier:
    def __init__(self):
        self.model = LogisticRegression(max_iter=1000)

    # train: fits model to given text inputs and true/false outputs
    # parameters: X = list of texts (chatbot messages); y = list of corresponding (known) labels (true/false)
    def train(self, X, y):
        self.model.fit(X, y)

    # predict: returns predicted true/false label for each text in a list
    # parameters: X = list of texts (chatbot messages)
    # return: numpy array of predicted true/false labels corresponding 
    def predict(self, X):
        return self.model.predict(X)

    # predict_proba: calculates probability of each predicted true/false label
    # parameters: X = list of texts (chatbot messages)
    # return: float representing probability of predicted true/false label
    def predict_proba(self, X):
        return self.model.predict_proba(X)

    # save: saves trained model to a .pkl file
    # parameters: path = path to file to which classifier should be saved
    def save(self, path):
        joblib.dump(self.model, path)

    # load: loads trained model from a .pkl file
    # parameters: path = path to file from which classifier should be loaded
    def load(self, path):
        self.model = joblib.load(path)