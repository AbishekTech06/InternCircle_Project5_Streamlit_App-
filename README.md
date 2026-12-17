# Titanic Survival Predictor (Project 05)

An interactive, beginner-friendly Streamlit web application that estimates Titanic passenger survival probability using a trained Decision Tree classifier. Built as an educational Data Science & AI portfolio project — it collects no personal data and is not intended as real-world advice.

## Live Demo & Screenshot

- **Live App:** `[Add your Streamlit Community Cloud URL here]`
- **Screenshot:**

  ![Titanic Survival Predictor Screenshot](screenshot.png)
  *(Replace `screenshot.png` with a screenshot of a prediction from the running app.)*

## Model Overview & Accuracy

- **Dataset:** Historical Titanic passenger dataset (`seaborn.load_dataset("titanic")`)
- **Features (in order):** `pclass`, `sex`, `age`, `fare`
- **Preprocessing:** Missing `age` values filled with the training split median (`28.5`), stratified 80/20 train-test split (`test_size=0.2`, `random_state=42`)
- **Model:** `DecisionTreeClassifier(max_depth=4, random_state=42)`
- **Test Accuracy:** **77.65%** (`0.7765`) from `train_model.py`

## Project Files

- `app.py` — Streamlit UI with `@st.cache_resource` model loading, input widgets with sensible ranges, `st.metric` survival probability output, educational caption, and friendly error handling for missing model files or invalid inputs
- `train_model.py` — Reproducible training script that fits the classifier, prints test accuracy, and saves `model.joblib` (including feature order)
- `model.joblib` — Pre-trained Decision Tree model bundle
- `requirements.txt` — Pinned Python dependencies (`streamlit`, `scikit-learn`, `pandas`, `joblib`, `seaborn`)
- `.gitignore` — Excludes `.venv/`, `__pycache__/`, and `project-5-guide.pdf`

## How to Run Locally

1. **Create and activate a Python 3.11 virtual environment:**
   ```bash
   python -m venv .venv
   # Windows PowerShell
   .\.venv\Scripts\Activate.ps1
   # macOS / Linux
   source .venv/bin/activate
   ```

2. **Install dependencies:**
   ```bash
   pip install -r requirements.txt
   ```

3. **(Optional) Retrain the model:**
   ```bash
   python train_model.py
   ```

4. **Launch the Streamlit app:**
   ```bash
   streamlit run app.py
   ```
