# Maggie Liu
# Description: Evaluator outputs a variety of performance metrics characterizing the model.

from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score, confusion_matrix

class Evaluator:
    # evaluate calculates accuracy, precision, recall, F1 score, and confusion matrix for the model
    # return: accuracy, precision, recall, F1 score, confusion matrix
    def evaluate(self, y_true, y_pred):
        return {
            "accuracy": accuracy_score(y_true, y_pred),
            "precision": precision_score(y_true, y_pred),
            "recall": recall_score(y_true, y_pred),
            "f1": f1_score(y_true, y_pred),
            "confusion_matrix": confusion_matrix(y_true, y_pred)
        }