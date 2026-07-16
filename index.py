from flask import Flask, render_template, request, jsonify
import joblib
import pandas as pd
import os

app = Flask(__name__, template_folder='templates', static_folder='static')

# Dummy model training agar file nahi hai toh (for demo)
if not os.path.exists('model.pkl'):
    from sklearn.ensemble import RandomForestClassifier
    import numpy as np
    X = np.random.rand(100, 4)
    y = np.random.randint(2, size=100)
    model = RandomForestClassifier().fit(X, y)
    joblib.dump(model, 'model.pkl')

model = joblib.load('model.pkl')

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():
    data = request.json
    features = [[
        float(data['age']),
        float(data['tenure']),
        float(data['monthly_charges']),
        float(data['total_charges'])
    ]]
    prediction = model.predict(features)
    result = "Churn" if prediction[0] == 1 else "Loyal"
    return jsonify({'prediction': result})

# Vercel needs this
def handler(event, context):
    return app(event, context)
# Ye lines check karo, agar nahi hain toh file ke end mein paste kar do
if __name__ == "__main__":
    print("Server start ho raha hai... Browser mein http://127.0.0.1:8000 kholo")
    app.run(debug=True, port=8000)