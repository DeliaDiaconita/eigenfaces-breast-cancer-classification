import numpy as np
import joblib

from pathlib import Path

from preprocesare_medicala import incarcare_date_medicale, preprocesare

from eigenfaces import centrare, selectie_componente, proiectare

from evaluare_componente import construire_baza

from clasificarea_probabilistica import antrenare_logistica, softmax, probabilitati_knn

from optimizare_clasificatori import knn_generalizat

from calibrare_probabilitati import (
    determinare_temperatura,
    softmax_calibrat,
    calcul_ece,
    brier_score,
    calcul_log_loss,
)

CALE_MODEL = Path(__file__).parent / "model_medical.pkl"


def antrenare_model(X_train, y_train, k=40):

    medie, B, valori, vectori_C = construire_baza(X_train)

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    coef, bias, clase = antrenare_logistica(Z, y_train, rata=0.05, iteratii=1500)

    return {
        "medie": medie,
        "W": W,
        "Z": Z,
        "y_train": y_train,
        "coef": coef,
        "bias": bias,
        "clase": clase,
    }


def proiectare_medicala(model, X):

    B = centrare(X.T, model["medie"])

    return proiectare(B, model["W"])


def predictie_knn(model, X, q=5, alfa=3):

    Z_noi = proiectare_medicala(model, X)

    rezultate = []

    for z in Z_noi.T:

        p = knn_generalizat(model["Z"], z, model["y_train"], q, alfa)

        rezultate.append([p[0], p[1]])

    return np.array(rezultate)


def calcul_scoruri_medicale(model, X):

    Z_noi = proiectare_medicala(model, X)

    return Z_noi.T @ model["coef"] + model["bias"]


def calibrare_model(model, X_cal, y_cal):

    scoruri = calcul_scoruri_medicale(model, X_cal)

    T, loss = determinare_temperatura(scoruri, y_cal, model["clase"])

    return T


def predictie_medicala(model, X, T=1):

    scoruri = calcul_scoruri_medicale(model, X)

    return softmax_calibrat(scoruri, T)


def calcul_auc(P, y_real):

    pozitive = P[y_real == 1, 1]
    negative = P[y_real == 0, 1]

    comparatii = pozitive[:, None] - negative[None, :]

    corecte = np.sum(comparatii > 0)

    egalitati = np.sum(comparatii == 0)

    return (corecte + 0.5 * egalitati) / (len(pozitive) * len(negative))


def evaluare_medicala(P, y_test):

    clase = np.array([0, 1])

    predictii = clase[np.argmax(P, axis=1)]

    tp = np.sum((predictii == 1) & (y_test == 1))
    tn = np.sum((predictii == 0) & (y_test == 0))
    fp = np.sum((predictii == 1) & (y_test == 0))
    fn = np.sum((predictii == 0) & (y_test == 1))

    return {
        "Acuratete": (tp + tn) / len(y_test),
        "Sensibilitate": tp / (tp + fn),
        "Specificitate": tn / (tn + fp),
        "ROC-AUC": calcul_auc(P, y_test),
        "Log Loss": calcul_log_loss(P, y_test, clase),
        "Brier Score": brier_score(P, y_test, clase) / 2,
        "ECE": calcul_ece(P, y_test, clase),
    }


if __name__ == "__main__":

    X_train, X_cal, X_test, y_train, y_cal, y_test = incarcare_date_medicale()

    X_train = preprocesare(X_train)
    X_cal = preprocesare(X_cal)
    X_test = preprocesare(X_test)

    model = antrenare_model(X_train, y_train)

    T = calibrare_model(model, X_cal, y_cal)

    rezultate = {
        "KNN simplu": evaluare_medicala(predictie_knn(model, X_test, alfa=0), y_test),
        "KNN ponderat": evaluare_medicala(predictie_knn(model, X_test), y_test),
        "Logistica initiala": evaluare_medicala(
            predictie_medicala(model, X_test), y_test
        ),
        "Logistica calibrata": evaluare_medicala(
            predictie_medicala(model, X_test, T), y_test
        ),
    }

    print("Temperatura optima:", round(T, 4))

    for nume, indicatori in rezultate.items():

        print("\n", nume)

        for indicator, valoare in indicatori.items():
            print(f"{indicator}: {valoare:.4f}")

    joblib.dump({"model": model, "temperatura": T}, CALE_MODEL)

    print("\nModel salvat cu succes.")
