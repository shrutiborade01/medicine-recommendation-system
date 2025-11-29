from flask import Flask, request, jsonify
import pickle  # For loading the model
import numpy as np

app = Flask(__name__)


# Load the trained ML model
model = pickle.load(open('model.pkl', 'rb'))

@app.route('/')
def home():
    return "ML Model Backend is Running!"

@app.route('/predict', methods=['POST'])
def predict():
    data = request.get_json()  # Get JSON data from request
    features = np.array(data['features']).reshape(1, -1)  # Convert to NumPy array
    prediction = model.predict(features)  # Make prediction
    return jsonify({'prediction': prediction.tolist()})  # Return JSON response

if __name__ == '__main__':
    app.run(debug=True)
