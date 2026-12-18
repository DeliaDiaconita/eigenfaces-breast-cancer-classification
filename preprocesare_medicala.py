import numpy as np
from pathlib import Path

CALE = Path(__file__).parent / "data" / "breastmnist_64.npz"


def incarcare_date_medicale():
    with np.load(CALE) as date:

        X_train = date["train_images"]
        X_cal = date["val_images"]
        X_test = date["test_images"]

        y_train = 1 - date["train_labels"].flatten()
        y_cal = 1 - date["val_labels"].flatten()
        y_test = 1 - date["test_labels"].flatten()

    return X_train, X_cal, X_test, y_train, y_cal, y_test


def preprocesare(imagini):
    X = imagini.astype(np.float64) / 255.0

    X = X.reshape(len(X), -1)

    return X


if __name__ == "__main__":

    X_train, X_cal, X_test, y_train, y_cal, y_test = incarcare_date_medicale()

    print("Antrenament:", X_train.shape)
    print("Calibrare:", X_cal.shape)
    print("Testare:", X_test.shape)

    print("Vectorizare:", preprocesare(X_train).shape)

    print("Distributia claselor:")
    print(np.unique(y_train, return_counts=True))
