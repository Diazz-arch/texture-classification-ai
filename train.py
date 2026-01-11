import os
import numpy as np
import pandas as pd
from extract_glcm import extract_glcm_features
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, confusion_matrix
import joblib

DATASET_PATH = "dataset"

X = []
y = []

print("Scanning dataset...")

for label in os.listdir(DATASET_PATH):
    class_path = os.path.join(DATASET_PATH, label)
    if not os.path.isdir(class_path):
        continue

    for file in os.listdir(class_path):
        img_path = os.path.join(class_path, file)
        try:
            features = extract_glcm_features(img_path)
            X.append(features)
            y.append(label)
        except:
            pass

X = np.array(X)
y = np.array(y)

print("Total samples:", len(X))

# Simpan tabel supervisi
df = pd.DataFrame(X)
df["class"] = y
df.to_csv("supervised_data.csv", index=False)

# Train model
X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2)

model = DecisionTreeClassifier()
model.fit(X_train, y_train)

# Evaluasi
y_pred = model.predict(X_test)
acc = accuracy_score(y_test, y_pred)
cm = confusion_matrix(y_test, y_pred)

print("Accuracy:", acc)

joblib.dump(model, "model.pkl")
np.save("confusion_matrix.npy", cm)

print("Model saved as model.pkl")