import pandas as pd
import matplotlib.pyplot as plt
import os

from sklearn.model_selection import train_test_split, cross_val_score
from sklearn.metrics import accuracy_score, precision_score, recall_score, f1_score
from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

from sklearn.neural_network import MLPClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.neighbors import KNeighborsClassifier

# Create folders
os.makedirs("figures", exist_ok=True)
os.makedirs("results", exist_ok=True)

# Load cleaned and normalized dataset
df = pd.read_csv("cleaned_seeds.csv")

feature_columns = [
    "Area",
    "Perimeter",
    "Compactness",
    "Kernel_Length",
    "Kernel_Width",
    "Asymmetry_Coefficient",
    "Kernel_Groove_Length"
]

X = df[feature_columns]
y = df["Variety"].astype(int)

# Train/Test split
# 70% training, 30% testing
X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.30,
    random_state=42,
    stratify=y
)

print("Training set size:", X_train.shape)
print("Test set size:", X_test.shape)

# =========================================================
# Function for hyperparameter experiments
# =========================================================

def run_experiments(model_name, experiments):
    results = []

    print(f"\n{model_name} Hyperparameter Experiments:")

    for exp_name, model in experiments:
        scores = cross_val_score(
            model,
            X_train,
            y_train,
            cv=5,
            scoring="accuracy"
        )

        mean_score = scores.mean()

        results.append({
            "Model": model_name,
            "Experiment": exp_name,
            "CV_Accuracy": round(mean_score, 4),
            "Parameters": str(model.get_params())
        })

        print(exp_name, "- CV Accuracy:", round(mean_score, 4))

    return pd.DataFrame(results)


# =========================================================
# 1. ANN experiments
# =========================================================

ann_experiments = [
    (
        "ANN Experiment 1",
        MLPClassifier(
            hidden_layer_sizes=(20,),
            activation="relu",
            max_iter=1000,
            random_state=42
        )
    ),
    (
        "ANN Experiment 2",
        MLPClassifier(
            hidden_layer_sizes=(50,),
            activation="relu",
            max_iter=1000,
            random_state=42
        )
    ),
    (
        "ANN Experiment 3",
        MLPClassifier(
            hidden_layer_sizes=(50, 25),
            activation="relu",
            max_iter=1000,
            random_state=42
        )
    )
]

ann_results = run_experiments("Artificial Neural Network", ann_experiments)

# =========================================================
# 2. Random Forest experiments
# =========================================================

rf_experiments = [
    (
        "RF Experiment 1",
        RandomForestClassifier(
            n_estimators=50,
            max_depth=3,
            random_state=42
        )
    ),
    (
        "RF Experiment 2",
        RandomForestClassifier(
            n_estimators=100,
            max_depth=5,
            random_state=42
        )
    ),
    (
        "RF Experiment 3",
        RandomForestClassifier(
            n_estimators=150,
            max_depth=None,
            random_state=42
        )
    )
]

rf_results = run_experiments("Random Forest", rf_experiments)

# =========================================================
# 3. kNN experiments
# =========================================================

knn_experiments = [
    (
        "kNN Experiment 1",
        KNeighborsClassifier(
            n_neighbors=3
        )
    ),
    (
        "kNN Experiment 2",
        KNeighborsClassifier(
            n_neighbors=5
        )
    ),
    (
        "kNN Experiment 3",
        KNeighborsClassifier(
            n_neighbors=7
        )
    )
]

knn_results = run_experiments("k-Nearest Neighbors", knn_experiments)

# Save all hyperparameter experiment results
all_experiment_results = pd.concat(
    [ann_results, rf_results, knn_results],
    ignore_index=True
)

all_experiment_results.to_csv(
    "results/hyperparameter_experiments.csv",
    index=False
)

# =========================================================
# Select best models manually based on CV accuracy
# =========================================================

all_models = {
    "Artificial Neural Network": ann_experiments,
    "Random Forest": rf_experiments,
    "k-Nearest Neighbors": knn_experiments
}

best_models = {}

for model_name, experiments in all_models.items():
    model_results = all_experiment_results[
        all_experiment_results["Model"] == model_name
    ]

    best_index = model_results["CV_Accuracy"].idxmax()
    best_experiment_name = all_experiment_results.loc[best_index, "Experiment"]

    for exp_name, model in experiments:
        if exp_name == best_experiment_name:
            best_models[model_name] = model

print("\nBest models selected from training data:")
for name, model in best_models.items():
    print(name, ":", model)

# =========================================================
# Final evaluation on TEST dataset
# =========================================================

final_results = []
prediction_table = pd.DataFrame()
prediction_table["Actual"] = y_test.values

for model_name, model in best_models.items():
    # Train the selected model on full training data
    model.fit(X_train, y_train)

    # Predict on test data
    y_pred = model.predict(X_test)

    prediction_table[model_name + "_Prediction"] = y_pred

    # Metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, average="weighted")
    recall = recall_score(y_test, y_pred, average="weighted")
    f1 = f1_score(y_test, y_pred, average="weighted")

    final_results.append({
        "Model": model_name,
        "Accuracy": round(accuracy, 4),
        "Precision": round(precision, 4),
        "Recall": round(recall, 4),
        "F1_Score": round(f1, 4)
    })

    # Confusion Matrix
    cm = confusion_matrix(y_test, y_pred)
    disp = ConfusionMatrixDisplay(confusion_matrix=cm)

    disp.plot()
    plt.title(f"Confusion Matrix - {model_name}")
    plt.tight_layout()

    file_name = model_name.lower().replace(" ", "_").replace("-", "")
    plt.savefig(f"figures/confusion_matrix_{file_name}.png")
    plt.close()

final_results_df = pd.DataFrame(final_results)
final_results_df.to_csv("results/final_model_results.csv", index=False)

prediction_table.to_csv("results/test_predictions.csv", index=False)

print("\nFinal Test Results:")
print(final_results_df)

print("\nPredictions saved as results/test_predictions.csv")
print("Final results saved as results/final_model_results.csv")
print("Confusion matrices saved in the figures folder.")