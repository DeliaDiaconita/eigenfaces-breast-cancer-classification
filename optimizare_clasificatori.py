import numpy as np
import matplotlib.pyplot as plt

from eigenfaces import selectie_componente, proiectare, proiectare_imagine_noua

from evaluare_componente import pregatire_date, construire_baza

from clasificarea_probabilistica import (
    cautare_vecini,
    probabilitati_knn,
    antrenare_logistica,
    probabilitati_logistica,
    predictie_clasa,
    softmax,
)


def knn_generalizat(Z, z, y_train, q, alfa):
    indici, distante = cautare_vecini(Z, z, q)

    etichete = y_train[indici]

    ponderi = 1 / (distante + 1e-10) ** alfa

    probabilitati = {}

    for c in np.unique(y_train):
        probabilitati[c] = np.sum(ponderi[etichete == c]) / np.sum(ponderi)

    return probabilitati


"""
np.clip(p, 1e-15, 1)	Limitează probabilitatea la intervalul specificat, evitând calcularea lui ln(0).
măsoară cât de greșite sunt probabilitățile atribuite de un algoritm claselor reale.

Spre deosebire de acuratețe, care verifică doar dacă răspunsul este corect sau greșit,
Log Loss ține cont și de probabilitatea atribuită răspunsului corect.
"""


def log_loss(y_real, predictii):
    pierderi = []

    for i in range(len(y_real)):
        p = predictii[i][y_real[i]]

        p = np.clip(p, 1e-15, 1)

        pierderi.append(-np.log(p))

    return np.mean(pierderi)


def indicatori_performanta(y_real, predictii):
    corecte = 0

    for i in range(len(y_real)):
        if predictie_clasa(predictii[i]) == y_real[i]:
            corecte += 1

    acuratete = corecte / len(y_real) * 100

    pierdere = log_loss(y_real, predictii)

    return acuratete, pierdere


def optimizare_knn(Z, Z_val, y_train, y_val):
    valori_q = [1, 3, 5, 7, 9]
    valori_alfa = [0, 1, 2, 3]

    rezultate = []

    for q in valori_q:
        for alfa in valori_alfa:

            predictii = []

            for z in Z_val:

                if alfa == 0:
                    p = probabilitati_knn(Z, z, y_train, q)
                else:
                    p = knn_generalizat(Z, z, y_train, q, alfa)

                predictii.append(p)

            acuratete, pierdere = indicatori_performanta(y_val, predictii)

            rezultate.append(
                {"q": q, "alfa": alfa, "acuratete": acuratete, "log_loss": pierdere}
            )

    return rezultate


def pierdere_antrenament(Z, y_train, coef, bias, clase):

    scoruri = Z.T @ coef + bias

    P = softmax(scoruri)

    predictii = []

    for i in range(len(y_train)):
        p = dict(zip(clase, P[i]))
        predictii.append(p)

    return log_loss(y_train, predictii)


def optimizare_logistica(Z, Z_val, y_train, y_val):

    rate = [0.01, 0.05, 0.1, 0.2]
    nr_iteratii = [100, 500, 1000, 1500]

    rezultate = []

    for rata in rate:
        for iteratii in nr_iteratii:

            coef, bias, clase = antrenare_logistica(Z, y_train, rata, iteratii)

            predictii = []

            for z in Z_val:
                p = probabilitati_logistica(z, coef, bias, clase)

                predictii.append(p)

            acuratete, pierdere = indicatori_performanta(y_val, predictii)

            loss_train = pierdere_antrenament(Z, y_train, coef, bias, clase)

            rezultate.append(
                {
                    "rata": rata,
                    "iteratii": iteratii,
                    "acuratete": acuratete,
                    "log_loss": pierdere,
                    "loss_train": loss_train,
                }
            )

    return rezultate


def configuratie_optima(rezultate):
    return max(rezultate, key=lambda r: (r["acuratete"], -r["log_loss"]))


def afisare_knn(rezultate):

    print("\nREZULTATE KNN")

    print(f"{'q':>5} {'Alfa':>8} " f"{'Acuratete':>12} {'Log Loss':>12}")

    for r in rezultate:
        print(
            f"{r['q']:5d} "
            f"{r['alfa']:8.1f} "
            f"{r['acuratete']:11.2f}% "
            f"{r['log_loss']:12.4f}"
        )


def afisare_logistica(rezultate):

    print("\nREZULTATE REGRESIE LOGISTICA")

    print(
        f"{'Rata':>8} {'Iteratii':>10} "
        f"{'Acuratete':>12} {'Loss val':>12} "
        f"{'Loss train':>12}"
    )

    for r in rezultate:
        print(
            f"{r['rata']:8.2f} "
            f"{r['iteratii']:10d} "
            f"{r['acuratete']:11.2f}% "
            f"{r['log_loss']:12.4f} "
            f"{r['loss_train']:12.4f}"
        )


def grafic_convergenta(rezultate):

    plt.figure(figsize=(10, 6))

    for rata in [0.01, 0.05, 0.1, 0.2]:

        date = [r for r in rezultate if r["rata"] == rata]

        iteratii = [r["iteratii"] for r in date]

        pierderi = [r["loss_train"] for r in date]

        plt.plot(iteratii, pierderi, marker="o", label=f"Rata = {rata}")

    plt.xlabel("Numar de iteratii")
    plt.ylabel("Cross-Entropy")
    plt.title("Convergenta Gradient Descent")
    plt.legend()
    plt.grid()
    plt.show()


if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = pregatire_date()

    medie, B, valori, vectori_C = construire_baza(X_train)

    k = 40

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    Z_val = [proiectare_imagine_noua(imagine, medie, W) for imagine in X_val]

    rezultate_knn = optimizare_knn(Z, Z_val, y_train, y_val)

    afisare_knn(rezultate_knn)

    rezultate_logistica = optimizare_logistica(Z, Z_val, y_train, y_val)

    afisare_logistica(rezultate_logistica)

    optim_knn = configuratie_optima(rezultate_knn)

    optim_logistica = configuratie_optima(rezultate_logistica)

    print("\nKNN OPTIM:")
    print(optim_knn)

    print("\nREGRESIE LOGISTICA OPTIMA:")
    print(optim_logistica)

    grafic_convergenta(rezultate_logistica)
