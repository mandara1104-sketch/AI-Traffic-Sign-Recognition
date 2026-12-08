
from flask import Flask, jsonify, request, send_from_directory
from pathlib import Path
from PIL import Image
import numpy as np
import tensorflow as tf

app = Flask(__name__)

# -------------------------------
# 1. Load trained AI model
# -------------------------------

MODEL_PATH = Path("traffic_sign_model.keras")

if not MODEL_PATH.exists():
    raise FileNotFoundError("Trained model file not found!")

model = tf.keras.models.load_model(MODEL_PATH)

print("AI Traffic Sign Model Loaded Successfully!")


# -------------------------------
# 2. Traffic sign class names
# -------------------------------

class_names = {
    0: "Speed limit (20 km/h)",
    1: "Speed limit (30 km/h)",
    2: "Speed limit (50 km/h)",
    3: "Speed limit (60 km/h)",
    4: "Speed limit (70 km/h)",
    5: "Speed limit (80 km/h)",
    6: "End of speed limit (80 km/h)",
    7: "Speed limit (100 km/h)",
    8: "Speed limit (120 km/h)",
    9: "No passing",
    10: "No passing for vehicles over 3.5 tons",
    11: "Right-of-way at next intersection",
    12: "Priority road",
    13: "Yield",
    14: "Stop",
    15: "No vehicles",
    16: "Vehicles over 3.5 tons prohibited",
    17: "No entry",
    18: "General caution",
    19: "Dangerous curve to the left",
    20: "Dangerous curve to the right",
    21: "Double curve",
    22: "Bumpy road",
    23: "Slippery road",
    24: "Road narrows on the right",
    25: "Road work",
    26: "Traffic signals",
    27: "Pedestrians",
    28: "Children crossing",
    29: "Bicycles crossing",
    30: "Beware of ice or snow",
    31: "Wild animals crossing",
    32: "End of all speed and passing limits",
    33: "Turn right ahead",
    34: "Turn left ahead",
    35: "Ahead only",
    36: "Go straight or right",
    37: "Go straight or left",
    38: "Keep right",
    39: "Keep left",
    40: "Roundabout mandatory",
    41: "End of no passing",
    42: "End of no passing by vehicles over 3.5 tons"
}


# -------------------------------
# 3. Home page
# -------------------------------

@app.route("/")
def home():
    return send_from_directory(".", "index.html")


# -------------------------------
# 4. Backend health check
# -------------------------------

@app.route("/api/health")
def health():
    return jsonify({
        "status": "success",
        "message": "AI Traffic Sign Recognition Backend is Running!"
    })


# -------------------------------
# 5. Traffic sign prediction
# -------------------------------

@app.route("/predict", methods=["POST"])
def predict():

    if "image" not in request.files:
        return jsonify({
            "error": "Please upload an image."
        }), 400

    file = request.files["image"]

    if file.filename == "":
        return jsonify({
            "error": "No image selected."
        }), 400

    try:
        # Read uploaded image
        image = Image.open(file.stream).convert("RGB")

        # Resize image
        image = image.resize((32, 32))

        # Convert into NumPy array
        image_array = np.array(
            image,
            dtype=np.uint8
        )

        # Add batch dimension
        image_array = np.expand_dims(
            image_array,
            axis=0
        )

        # AI model prediction
        predictions = model.predict(
            image_array,
            verbose=0
        )

        # Find predicted class
        predicted_class = int(
            np.argmax(predictions[0])
        )

        # Calculate confidence
        confidence = float(
            np.max(predictions[0]) * 100
        )

        # Get traffic sign name
        sign_name = class_names[predicted_class]

        # Return result
        return jsonify({
            "status": "success",
            "class_id": predicted_class,
            "class_name": sign_name,
            "confidence": round(confidence, 2)
        })

    except Exception as error:

        return jsonify({
            "error": str(error)
        }), 400


# -------------------------------
# 6. Run Flask application
# -------------------------------

if __name__ == "__main__":
    app.run(debug=True)
