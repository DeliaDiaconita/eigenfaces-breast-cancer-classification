import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

from eigenfaces import selectie_componente, proiectare, proiectare_imagine_noua

from evaluare_componente import construire_baza

from clasificarea_probabilistica import antrenare_logistica, softmax

from optimizare_clasificatori import log_loss

"""
ECE (Expected Calibration Error)

Diferența medie ponderată dintre încrederea modelului și frecvența predicțiilor corecte.
Verificăm dacă modelul este prea sigur sau prea nesigur în predicțiile sale.

Brier Score

Media sumelor pătratelor diferențelor dintre probabilitățile estimate și rezultatele reale.
Evaluăm cât de apropiate sunt probabilitățile estimate de rezultatele reale.

Temperatura (T)
Parametru prin care ajustăm probabilitățile generate de Softmax.
Îmbunătățim calibrarea probabilităților fără să schimbăm clasa prezisă sau acuratețea.
"""


def pregatire_date_calibrare():
    date = fetch_olivetti_faces()

    X = date.images.astype(np.float64)
    y = date.target

    X_train, X_temp, y_train, y_temp = train_test_split(
        X, y, test_size=0.4, random_state=123, stratify=y
    )

    X_cal, X_test, y_cal, y_test = train_test_split(
        X_temp, y_temp, test_size=0.5, random_state=123, stratify=y_temp
    )

    return X_train, X_cal, X_test, y_train, y_cal, y_test


def calcul_scoruri(imagini, medie, W, coef, bias):
    scoruri = []

    for imagine in imagini:
        z = proiectare_imagine_noua(imagine, medie, W)

        x = z.reshape(1, -1)

        s = x @ coef + bias

        scoruri.append(s.flatten())

    return np.array(scoruri)


def softmax_calibrat(scoruri, temperatura):
    return softmax(scoruri / temperatura)


def calcul_log_loss(P, y_real, clase):
    predictii = []

    for i in range(len(P)):
        predictii.append(dict(zip(clase, P[i])))

    return log_loss(y_real, predictii)


def determinare_temperatura(scoruri, y_cal, clase):

    temperaturi = np.logspace(-1, 1, 101)

    temperatura_optima = 1
    pierdere_minima = float("inf")

    for T in temperaturi:

        P = softmax_calibrat(scoruri, T)

        pierdere = calcul_log_loss(P, y_cal, clase)

        if pierdere < pierdere_minima:
            pierdere_minima = pierdere
            temperatura_optima = T

    return temperatura_optima, pierdere_minima


def brier_score(P, y_real, clase):

    Y = y_real[:, None] == clase[None, :]

    erori = (P - Y) ** 2

    return np.mean(np.sum(erori, axis=1))


def intervale_calibrare(P, y_real, clase, nr=10):

    incredere = np.max(P, axis=1)

    predictii = clase[np.argmax(P, axis=1)]

    corecte = predictii == y_real

    intervale = np.linspace(0, 1, nr + 1)

    rezultate = []

    for i in range(nr):

        if i == nr - 1:
            masca = (incredere >= intervale[i]) & (incredere <= intervale[i + 1])
        else:
            masca = (incredere >= intervale[i]) & (incredere < intervale[i + 1])

        n = np.sum(masca)

        if n > 0:
            rezultate.append(
                {
                    "n": n,
                    "incredere": np.mean(incredere[masca]),
                    "acuratete": np.mean(corecte[masca]),
                }
            )

    return rezultate


def calcul_ece(P, y_real, clase):

    rezultate = intervale_calibrare(P, y_real, clase)

    ece = 0

    for r in rezultate:

        pondere = r["n"] / len(y_real)

        diferenta = abs(r["acuratete"] - r["incredere"])

        ece += pondere * diferenta

    return ece


def evaluare_calibrare(P, y_real, clase):

    predictii = clase[np.argmax(P, axis=1)]

    acuratete = np.mean(predictii == y_real) * 100

    return {
        "acuratete": acuratete,
        "log_loss": calcul_log_loss(P, y_real, clase),
        "brier": brier_score(P, y_real, clase),
        "ece": calcul_ece(P, y_real, clase),
    }


def grafic_calibrare(P_initial, P_calibrat, y_real, clase):

    plt.figure(figsize=(8, 8))

    plt.plot([0, 1], [0, 1], linestyle="--", label="Calibrare perfecta")

    for P, nume in [
        (P_initial, "Inainte de calibrare"),
        (P_calibrat, "Dupa calibrare"),
    ]:

        rezultate = intervale_calibrare(P, y_real, clase)

        x = [r["incredere"] for r in rezultate]
        y = [r["acuratete"] for r in rezultate]

        plt.plot(x, y, marker="o", label=nume)

    plt.xlabel("Incredere medie")
    plt.ylabel("Acuratete reala")
    plt.title("Reliability Diagram")
    plt.xlim(0, 1)
    plt.ylim(0, 1)
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":

    X_train, X_cal, X_test, y_train, y_cal, y_test = pregatire_date_calibrare()

    medie, B, valori, vectori_C = construire_baza(X_train)

    k = 40

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    coef, bias, clase = antrenare_logistica(Z, y_train, rata=0.05, iteratii=1500)

    scoruri_cal = calcul_scoruri(X_cal, medie, W, coef, bias)

    T, loss_cal = determinare_temperatura(scoruri_cal, y_cal, clase)

    scoruri_test = calcul_scoruri(X_test, medie, W, coef, bias)

    P_initial = softmax(scoruri_test)

    P_calibrat = softmax_calibrat(scoruri_test, T)

    initial = evaluare_calibrare(P_initial, y_test, clase)

    calibrat = evaluare_calibrare(P_calibrat, y_test, clase)

    print("Temperatura optima:", round(T, 4))
    print("Log Loss calibrare:", round(loss_cal, 4))

    print("\nREZULTATE PE TEST")
    print(f"{'Indicator':<15} {'Initial':>12} {'Calibrat':>12}")

    for indicator in initial:
        print(
            f"{indicator:<15} "
            f"{initial[indicator]:12.4f} "
            f"{calibrat[indicator]:12.4f}"
        )

    grafic_calibrare(P_initial, P_calibrat, y_test, clase)
