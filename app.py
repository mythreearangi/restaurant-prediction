from flask import Flask, render_template, request
import pickle
import numpy as np

app = Flask(__name__)
model = pickle.load(open('models/tips_model.pkl', 'rb'))

@app.route('/')
def home():
    return render_template('index.html')

@app.route('/predict', methods=['POST'])
def predict():

    total_bill = float(request.form['total_bill'])
    sex = int(request.form['sex'])
    smoker = int(request.form['smoker'])
    day = int(request.form['day'])
    time = int(request.form['time'])
    size = int(request.form['size'])

    features = np.array([[total_bill, sex, smoker, day, time, size]])

    prediction = model.predict(features)

    output = round(prediction[0], 2)

    return render_template(
        'index.html',
        prediction_text=f'Predicted Tip Amount: ${output}'
    )

if __name__ == '__main__':
    app.run(debug=True)