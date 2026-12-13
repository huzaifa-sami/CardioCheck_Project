
import pandas as pd
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.impute import SimpleImputer
from sklearn.preprocessing import StandardScaler

# 1. Dataset columns
columns = [
    "age", "sex", "cp", "trestbps", "chol",
    "fbs", "restecg", "thalach", "exang",
    "oldpeak", "slope", "ca", "thal", "target"
]

# 2. Load dataset
data = pd.read_csv(
    "data/processed.cleveland.data",
    names=columns,
    na_values="?"
)

# 3. Convert all columns to numeric
data = data.apply(pd.to_numeric)

print("Original Dataset Shape:", data.shape)

# 4. Convert target into binary classification
data["target"] = (data["target"] > 0).astype(int)

print("\nTarget Distribution:")
print(data["target"].value_counts())

# 5. Separate features and target
X = data.drop("target", axis=1)
y = data["target"]

# 6. Split dataset (80% training, 20% testing)
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.20,
    random_state=42,
    stratify=y
)

# 7. Handle missing values
imputer = SimpleImputer(strategy="median")

X_train = pd.DataFrame(
    imputer.fit_transform(X_train),
    columns=X.columns,
    index=X_train.index
)

X_test = pd.DataFrame(
    imputer.transform(X_test),
    columns=X.columns,
    index=X_test.index
)

# 8. Standardize features
scaler = StandardScaler()

X_train = pd.DataFrame(
    scaler.fit_transform(X_train),
    columns=X.columns,
    index=X_train.index
)

X_test = pd.DataFrame(
    scaler.transform(X_test),
    columns=X.columns,
    index=X_test.index
)

# 9. Display final results
print("\nTraining Data Shape:", X_train.shape)
print("Testing Data Shape:", X_test.shape)

print("\nMissing Values After Imputation:")
print(X_train.isnull().sum().sum())
print(X_test.isnull().sum().sum())

# 10. Class balance chart
plt.figure(figsize=(6, 4))
sns.countplot(x=y, hue=y, legend=False)
plt.title("Heart Disease Class Distribution")
plt.xlabel("Heart Disease (0 = No, 1 = Yes)")
plt.ylabel("Number of Patients")
plt.tight_layout()
plt.savefig("data/class_distribution.png")
plt.close()

print("\nClass distribution chart saved successfully!")
print("MODEL TRAINING STARTED!")

print("\nClass distribution chart saved successfully!")

from sklearn.linear_model import LogisticRegression
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier
from sklearn.model_selection import cross_val_score
from sklearn.metrics import (
    accuracy_score,
    precision_score,
    recall_score,
    f1_score,
    classification_report
)

# 11. Define Machine Learning models
print("MODEL TRAINING STARTED!")
models = {
    "Logistic Regression": LogisticRegression(max_iter=1000),
    "Decision Tree": DecisionTreeClassifier(random_state=42),
    "Random Forest": RandomForestClassifier(
        n_estimators=100,
        random_state=42
    )
}

results = []

# 12. Train and evaluate models
for name, model in models.items():

    print("\n==============================")
    print(name)
    print("==============================")

    # Train model
    model.fit(X_train, y_train)

    # Predict test data
    y_pred = model.predict(X_test)

    # Evaluation metrics
    accuracy = accuracy_score(y_test, y_pred)
    precision = precision_score(y_test, y_pred, zero_division=0)
    recall = recall_score(y_test, y_pred, zero_division=0)
    f1 = f1_score(y_test, y_pred, zero_division=0)

    # 5-fold cross-validation on training data
    cv_scores = cross_val_score(
        model, X_train, y_train,
        cv=5,
        scoring="recall"
    )

    print("Accuracy:", round(accuracy, 3))
    print("Precision:", round(precision, 3))
    print("Recall:", round(recall, 3))
    print("F1 Score:", round(f1, 3))
    print("5-Fold CV Recall:", round(cv_scores.mean(), 3))

    print("\nClassification Report:")
    print(classification_report(y_test, y_pred, zero_division=0))

    results.append({
        "Model": name,
        "Accuracy": accuracy,
        "Precision": precision,
        "Recall": recall,
        "F1 Score": f1,
        "CV Recall": cv_scores.mean()
    })

# 13. Compare all models
results_df = pd.DataFrame(results)

print("\n--- MODEL COMPARISON ---")
print(results_df.round(3).to_string(index=False))

from sklearn.metrics import confusion_matrix, ConfusionMatrixDisplay

# 14. Confusion matrices for all models

for name, model in models.items():

    y_pred = model.predict(X_test)

    cm = confusion_matrix(y_test, y_pred)

    display = ConfusionMatrixDisplay(
        confusion_matrix=cm,
        display_labels=["No Disease", "Disease"]
    )

    display.plot(cmap="Blues")
    plt.title(f"Confusion Matrix - {name}")
    plt.tight_layout()

    # Save confusion matrix
    filename = name.lower().replace(" ", "_")
    plt.savefig(f"data/{filename}_confusion_matrix.png")

    plt.close()

print("\nAll confusion matrices saved successfully!")

# 15. Random Forest Feature Importance

rf_model = models["Random Forest"]

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 6))

sns.barplot(
    x=importance.values,
    y=importance.index,
    hue=importance.index,
    legend=False
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("data/feature_importance.png")
plt.close()

print("\nFeature importance chart saved successfully!")
print(importance)
# 15. Random Forest Feature Importance

rf_model = models["Random Forest"]

importance = pd.Series(
    rf_model.feature_importances_,
    index=X.columns
).sort_values(ascending=False)

plt.figure(figsize=(9, 6))

sns.barplot(
    x=importance.values,
    y=importance.index,
    hue=importance.index,
    legend=False
)

plt.title("Random Forest Feature Importance")
plt.xlabel("Importance")
plt.ylabel("Features")
plt.tight_layout()

plt.savefig("data/feature_importance.png")
plt.close()

print("\nFeature Importance Chart Saved Successfully!")
print(importance)
# 16. Save trained model and preprocessing objects

import joblib

joblib.dump(rf_model, "models/random_forest_model.pkl")
joblib.dump(imputer, "models/imputer.pkl")
joblib.dump(scaler, "models/scaler.pkl")

print("\nModel and preprocessing objects saved successfully!")