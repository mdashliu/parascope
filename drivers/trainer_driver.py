# Maggie Liu
# Description: TrainerDriver is the main class that calls the program's training phase. 
# First, it uses DataLoader to load the data.
# Then, it uses EmbeddingGenerator to convert the texts to embeddings.
# Then, it creates a training-validation-testing (80/10/10) split of the data.
# Then, it uses Classifier to train the baseline model and uses Evaluator to calculator the specified performance metrics.
# Then, it uses a parameter grid to search for the best combination of regularization strength, class weight, and solver.
# Then, it outputs the performance metrics for the baseline and tuned models as well as the best set of parameters.
# Then, TrainerDriver saves the trained model for future use.
# Finally,the program runs a final evaluation of the tuned model on the testing set.

from core.data_loader import DataLoader
from core.embedding_generator import EmbeddingGenerator
from core.classifier import Classifier
from core.evaluator import Evaluator
from sklearn.model_selection import train_test_split
from sklearn.model_selection import GridSearchCV
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import accuracy_score, precision_recall_fscore_support, confusion_matrix
import joblib

def main():
    # load data
    loader = DataLoader("parasociality_dataset_v2.csv")
    texts, labels = loader.load_data()
    
    # embed texts from CSV
    embedder = EmbeddingGenerator()
    X = embedder.encode(texts)

    # split 80% of data as training data
    X_train, X_temp, y_train, y_temp = train_test_split(
    X, labels, test_size=0.20, random_state=42, stratify=labels
    )

    # split 10% of data as validation data, 10% as testing data
    X_val, X_test, y_val, y_test = train_test_split(
        X_temp, y_temp, test_size=0.50, random_state=42, stratify=y_temp
    )

    # creates evaluator
    evaluator = Evaluator()

    # creates and trains baseline classifier (not tuned)
    baseline = Classifier()
    baseline.train(X_train, y_train)

    # baseline model predicts labels for texts in validation stats & outputs performance metrics
    baseline_preds = baseline.predict(X_val)
    baseline_metrics = evaluator.evaluate(y_val, baseline_preds)
    
    # parameters to change and maximize model performance:
    # C = (inverse of) regularization strength; high C = more flexible model
    # class_weight = none or balanced (prioritze penalizing mistakes on minority (parasocial = true) class as there are slightly fewer examples for this class)
    # solver = two different algorithms for determining model weights; lbfgs is default, liblinear is better for small dataset
    param_grid = {
        "C": [0.001, 0.01, 0.1, 1, 10],
        "class_weight": [None, "balanced"],
        "solver": ["lbfgs", "liblinear"],
    }

    # tests different combinations of parameters above to obtain highest f1 score
    grid = GridSearchCV(
        LogisticRegression(max_iter=1000),
        param_grid,
        scoring="f1",
        cv=5,
        n_jobs=-1
    )

    grid.fit(X_train, y_train)

    best_model = grid.best_estimator_

    # saves best model and tuned model and evaluates 
    tuned = Classifier()
    tuned.model = best_model

    tuned_preds = tuned.predict(X_val)
    tuned_metrics = evaluator.evaluate(y_val, tuned_preds)

    # outputs performance metrics for baseline and tuned models, best hyperparameters
    print("Baseline metrics:", baseline_metrics)
    print("Tuned metrics:", tuned_metrics)
    print("Best hyperparameters:", grid.best_params_)

    # saves tuned model to pkl file
    tuned.save("parasocial_model.pkl")

    # evaluates and prints final evaluation on testing set
    test_preds = tuned.predict(X_test)

    test_metrics = evaluator.evaluate(y_test, test_preds)

    print("\nFINAL TEST RESULTS")
    print("Accuracy:", test_metrics["accuracy"])
    print("Precision:", test_metrics["precision"])
    print("Recall:", test_metrics["recall"])
    print("F1:", test_metrics["f1"])
    print("Confusion Matrix:\n", test_metrics["confusion_matrix"])

if __name__ == "__main__":
    main()