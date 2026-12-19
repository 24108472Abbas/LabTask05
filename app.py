from flask import Flask, render_template, request
import pandas as pd
import joblib
from tensorflow import keras

app = Flask(__name__)

model = keras.models.load_model("model/ann_model.keras")
scaler_x = joblib.load("model/scaler_x.pkl")
scaler_y = joblib.load("model/scaler_y.pkl")
feature_columns = joblib.load("model/feature_columns.pkl")

species_list = ["Adelie", "Chinstrap", "Gentoo"]
island_list = ["Biscoe", "Dream", "Torgersen"]
sex_list = ["MALE", "FEMALE"]

number_fields = {
    "bill_length_mm": ("Bill Length (mm)", 30, 65),
    "bill_depth_mm": ("Bill Depth (mm)", 10, 25),
    "flipper_length_mm": ("Flipper Length (mm)", 160, 240)
}


@app.route("/")
def home():
    return render_template("index.html", species_list=species_list, island_list=island_list,
                           sex_list=sex_list, error=None, values={})


@app.route("/predict", methods=["GET", "POST"])
def predict():
    if request.method == "GET":
        return home()

    values = request.form.to_dict()
    error = None
    numbers = {}

    for field in number_fields:
        label, low, high = number_fields[field]
        text = values.get(field, "").strip()

        if text == "":
            error = label + " is empty. Please fill all the fields."
            break

        try:
            number = float(text)
        except ValueError:
            error = label + " must be a number."
            break

        if number < low or number > high:
            error = label + " must be between " + str(low) + " and " + str(high) + "."
            break

        numbers[field] = number

    if error is None:
        if values.get("species") not in species_list:
            error = "Please select a valid species."
        elif values.get("island") not in island_list:
            error = "Please select a valid island."
        elif values.get("sex") not in sex_list:
            error = "Please select a valid sex."

    if error is not None:
        return render_template("index.html", species_list=species_list, island_list=island_list,
                               sex_list=sex_list, error=error, values=values)

    row = {
        "bill_length_mm": numbers["bill_length_mm"],
        "bill_depth_mm": numbers["bill_depth_mm"],
        "flipper_length_mm": numbers["flipper_length_mm"],
        "species": values["species"],
        "island": values["island"],
        "sex": values["sex"]
    }

    data = pd.DataFrame([row])
    data = pd.get_dummies(data, columns=["species", "island", "sex"], dtype=int)
    data = data.reindex(columns=feature_columns, fill_value=0)

    data_scaled = scaler_x.transform(data)
    prediction_scaled = model.predict(data_scaled, verbose=0)
    prediction = scaler_y.inverse_transform(prediction_scaled)[0][0]

    return render_template("result.html", prediction=round(float(prediction), 1),
                           kg=round(float(prediction) / 1000, 2), row=row)


if __name__ == "__main__":
    app.run(debug=True)
