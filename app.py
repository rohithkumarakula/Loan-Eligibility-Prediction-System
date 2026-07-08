from flask import Flask, render_template, request
import joblib
import pandas as pd

app = Flask(__name__)

# Load trained model
model = joblib.load("model.pkl")


@app.route("/")
def home():
    return render_template("index.html")


@app.route("/predict", methods=["POST"])
def predict():

    # Get data from form
    data = {
        "Gender": int(request.form["Gender"]),
        "Married": int(request.form["Married"]),
        "Dependents": int(request.form["Dependents"]),
        "Education": int(request.form["Education"]),
        "Self_Employed": int(request.form["Self_Employed"]),
        "ApplicantIncome": float(request.form["ApplicantIncome"]),
        "CoapplicantIncome": float(request.form["CoapplicantIncome"]),
        "LoanAmount": float(request.form["LoanAmount"]),
        "Loan_Amount_Term": float(request.form["Loan_Amount_Term"]),
        "Credit_History": float(request.form["Credit_History"]),
        "Property_Area": int(request.form["Property_Area"])
    }

    # Convert input into DataFrame
    input_df = pd.DataFrame([data])

    # Make prediction
    prediction = model.predict(input_df)[0]

    # Get confidence score
    probability = model.predict_proba(input_df)
    confidence = round(max(probability[0]) * 100, 2)

    # Prediction result
    if prediction == 1:
        result = "✅ Loan Approved"
    else:
        result = "❌ Loan Rejected"

    # Credit history text
    credit = "Good" if data["Credit_History"] == 1 else "Bad"

    # Send data to result page
    return render_template(
        "result.html",
        prediction=result,
        confidence=confidence,
        income=data["ApplicantIncome"],
        co_income=data["CoapplicantIncome"],
        loan=data["LoanAmount"],
        term=data["Loan_Amount_Term"],
        credit=credit
    )


if __name__ == "__main__":
    app.run(debug=True)