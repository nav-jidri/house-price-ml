from pathlib import Path

import joblib
from sklearn.datasets import fetch_california_housing
from sklearn.linear_model import LinearRegression

MODEL_PATH = Path(__file__).resolve().with_name("model.pkl")


def train_model() -> LinearRegression:
    housing = fetch_california_housing()
    model = LinearRegression()
    model.fit(housing.data, housing.target)
    joblib.dump(model, MODEL_PATH)
    return model


if __name__ == "__main__":
    train_model()
