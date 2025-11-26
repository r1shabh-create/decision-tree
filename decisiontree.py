# ----------------------------------------------------------
# Decision Tree Classifier Implementation & Visualization
# ----------------------------------------------------------

# Import libraries
import numpy as np
import seaborn as sns
import matplotlib.pyplot as plt
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier, plot_tree
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

# ----------------------------------------------------------
# 1. Load Dataset
# ----------------------------------------------------------
data = load_iris()
X = data.data
y = data.target

print("Feature Names:", data.feature_names)
print("Target Names:", data.target_names)

# ----------------------------------------------------------
# 2. Train-Test Split
# ----------------------------------------------------------
X_train, X_test, y_train, y_test = train_test_split(
    X, y, test_size=0.3, random_state=42
)

# ----------------------------------------------------------
# 3. Build the Decision Tree Model
# ----------------------------------------------------------
model = DecisionTreeClassifier(
    criterion='gini',        # or 'entropy'
    max_depth=3,             # limit depth for cleaner visualization
    random_state=42
)

model.fit(X_train, y_train)

# ----------------------------------------------------------
# 4. Make Predictions
# ----------------------------------------------------------
y_pred = model.predict(X_test)

# ----------------------------------------------------------
# 5. Evaluate Model
# ----------------------------------------------------------
print("\nAccuracy:", accuracy_score(y_test, y_pred))
print("\nClassification Report:\n", classification_report(y_test, y_pred))

# Confusion matrix
cm = confusion_matrix(y_test, y_pred)

plt.figure(figsize=(6, 4))
sns.heatmap(cm, annot=True, cmap="Blues", fmt="d",
            xticklabels=data.target_names,
            yticklabels=data.target_names)
plt.title("Confusion Matrix")
plt.xlabel("Predicted")
plt.ylabel("Actual")
plt.show()

# ----------------------------------------------------------
# 6. Visualize the Decision Tree
# ----------------------------------------------------------
plt.figure(figsize=(18, 10))
plot_tree(
    model,
    filled=True,
    feature_names=data.feature_names,
    class_names=data.target_names,
    rounded=True
)
plt.title("Decision Tree Visualization")
plt.show()
