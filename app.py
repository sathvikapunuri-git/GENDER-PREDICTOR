from flask import Flask, render_template, request
import joblib

app = Flask(__name__)

# Load Model
model = joblib.load("gender_model.pkl")
vectorizer = joblib.load("vectorizer.pkl")

@app.route("/", methods=["GET", "POST"])
def home():
    prediction = ""

    if request.method == "POST":
        name = request.form["name"]

        data = vectorizer.transform([name])
        prediction = model.predict(data)[0]

    return render_template("index.html", prediction=prediction)

if __name__ == "__main__":
    app.run(debug=True)