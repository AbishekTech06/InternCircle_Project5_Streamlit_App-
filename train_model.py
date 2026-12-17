"""Train and save a Decision Tree classifier on the Titanic dataset."""

from pathlib import Path

import joblib
import seaborn as sns
from sklearn.metrics import accuracy_score
from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier

FEATURES = ["pclass", "sex", "age", "fare"]
SEX_ENCODING = {"female": 1, "male": 0}
MODEL_PATH = Path(__file__).resolve().parent / "model.joblib"


def load_titanic_data():
    """Load the Titanic dataset and prepare features and target."""
    df = sns.load_dataset("titanic").copy()
    df = df.dropna(subset=["pclass", "sex", "fare", "survived"])

    X = df[FEATURES].copy()
    X["sex"] = X["sex"].map(SEX_ENCODING)
    y = df["survived"].astype(int)
    return X, y


def train_and_save_model() -> float:
    """Train the Decision Tree pipeline, print test accuracy, and save model.joblib."""
    X, y = load_titanic_data()

    X_train, X_test, y_train, y_test = train_test_split(
        X,
        y,
        test_size=0.2,
        random_state=42,
        stratify=y,
    )

    # Fill missing ages using only the training split median to avoid data leakage.
    age_median = float(X_train["age"].median())
    X_train = X_train.copy()
    X_test = X_test.copy()
    X_train["age"] = X_train["age"].fillna(age_median)
    X_test["age"] = X_test["age"].fillna(age_median)

    classifier = DecisionTreeClassifier(max_depth=4, random_state=42)
    classifier.fit(X_train[FEATURES], y_train)

    predictions = classifier.predict(X_test[FEATURES])
    test_accuracy = float(accuracy_score(y_test, predictions))

    bundle = {
        "model": classifier,
        "features": FEATURES,
        "sex_encoding": SEX_ENCODING,
        "age_median": age_median,
        "test_accuracy": test_accuracy,
    }
    joblib.dump(bundle, MODEL_PATH)

    print(f"Saved model to {MODEL_PATH.name} with features: {FEATURES}")
    print(f"Training age median: {age_median:.1f}")
    print(f"Test accuracy: {test_accuracy:.4f} ({test_accuracy:.2%})")
    return test_accuracy


if __name__ == "__main__":
    train_and_save_model()
