from flask import Flask, request, jsonify, render_template
import cv2
import numpy as np
import joblib
from extract_glcm import extract_glcm_features

app = Flask(__name__)
model = joblib.load("model.pkl")

@app.route("/")
def home():
    return render_template("index.html")

@app.route("/predict", methods=["POST"])
def predict():
    try:
        file = request.files["image"]

        img = cv2.imdecode(np.frombuffer(file.read(), np.uint8), cv2.IMREAD_GRAYSCALE)
        img = cv2.resize(img, (64,64))

        # Extract 16 GLCM features
        features = extract_glcm_features(img)   # sudah numpy array (16,)
        feature_vector = features.reshape(1, -1)

        # Predict class
        pred_class = model.predict(feature_vector)[0]

        # Predict probabilities (confidence)
        probs = model.predict_proba(feature_vector)[0]
        class_index = list(model.classes_).index(pred_class)
        confidence = float(probs[class_index]) * 100

        return jsonify({
        "class": str(pred_class),
        "confidence": round(confidence, 2),
        "glcm": {
            "contrast": float(np.mean(features[0:4])),
            "correlation": float(np.mean(features[4:8])),
            "energy": float(np.mean(features[8:12])),
            "homogeneity": float(np.mean(features[12:16]))
            }
        })


    except Exception as e:
        return jsonify({"error": str(e)})

if __name__ == "__main__":
    app.run(debug=True)