# Lab Task 5 - Question 1: Flask Application for the ANN Model

**Student:** Abbas Hussain | **Reg. No:** 24108472 | **Class:** BS(AI)-5C

A Flask web application that loads the trained ANN model (Palmer Penguins, regression) and predicts the body mass of a penguin from a web form.

## Files

- `app.py` - Flask application (validation, preprocessing, prediction)
- `train_model.py` - trains the ANN and saves the model and preprocessing files
- `penguins.csv` - dataset
- `model/` - saved ANN model, two scalers and the feature column order
- `templates/` - `index.html` (form page) and `result.html` (result page)
- `static/style.css` - styling

## How to Run

1. Open a terminal in this folder.
2. Install the libraries: `pip install -r requirements.txt`
3. Start the app: `python app.py`
4. Open `http://127.0.0.1:5000` in the browser.

If the model does not load because of a library version difference, run `python train_model.py` once and then start the app again.
