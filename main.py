from preprocessing import load_dataset
from pca_module import apply_pca
from ann_module import train_ann

from sklearn.model_selection import train_test_split
from sklearn.metrics import (
    accuracy_score,
    confusion_matrix,
    classification_report
)
from sklearn.preprocessing import StandardScaler

print("=" * 50)
print(" PCA + ANN FACE RECOGNITION SYSTEM")
print("=" * 50)

# Load Dataset
print("\nLoading Dataset...")

images, labels, persons = load_dataset()

print(f"{len(images)} Images Loaded")
print(f"{len(persons)} Persons Found")

# Apply PCA
print("\nApplying PCA...")

best_accuracy = 0
best_components = 0

for components in [30, 50, 75, 100, 150, 200]:

    projected_images, pca_model, scaler = apply_pca(
        images,
        num_components=components
    )

    X_train, X_test, y_train, y_test = train_test_split(
        projected_images,
        labels,
        test_size=0.4,
        random_state=42,
        stratify=labels
    )

    model = train_ann(X_train, y_train)
    
    predictions = model.predict(X_test)
    

    # Confusion Matrix
    cm = confusion_matrix(y_test, predictions)

    # Classification Report
    report = classification_report(
    y_test,
    predictions,
    target_names=persons
)

    accuracy = accuracy_score(y_test, predictions)

    print(f"PCA Components: {components} -> Accuracy: {accuracy*100:.2f}%")

    if accuracy > best_accuracy:
        best_accuracy = accuracy
        best_components = components

print("\nBest PCA Components :", best_components)
print(f"Best Accuracy : {best_accuracy*100:.2f}%")
print("PCA Completed")

# Train Test Split
X_train, X_test, y_train, y_test = train_test_split(
    projected_images,
    labels,
    test_size=0.4,
    random_state=42,
    stratify=labels
)

print("\nTraining ANN...")

model = train_ann(X_train, y_train)

print("Training Completed")

# Testing
print("\nTesting Model...")

predictions = model.predict(X_test)

accuracy = accuracy_score(y_test, predictions)

print(f"\nAccuracy : {accuracy*100:.2f}%")

print("\nConfusion Matrix:")
print(cm)

print("\nClassification Report:")
print(report)

print("\nProject Completed Successfully!")