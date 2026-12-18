import numpy as np
import matplotlib.pyplot as plt
import time

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

from eigenfaces import *


def pregatire_date():
    date = fetch_olivetti_faces()

    X = date.images.astype(np.float64)
    y = date.target

    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42, stratify=y
    )

    X_train, X_val, y_train, y_val = train_test_split(
        X_train, y_train, test_size=0.25, random_state=42, stratify=y_train
    )

    return X_train, X_val, X_test, y_train, y_val, y_test


def construire_baza(imagini):
    X = vectorizare(imagini)
    medie = calcul_medie(X)
    B = centrare(X, medie)

    L = matrice_gram(B)

    valori, vectori_L = descompunere_spectrala(L)

    valori, vectori_L = eliminare_componente_nule(valori, vectori_L)

    vectori_C = reconstruire_vectori(B, vectori_L)

    return medie, B, valori, vectori_C


"""
time.perf_counter()	Returnează timpul unui cronometru de înaltă precizie.
stop - start	Calculează durata execuției, în secunde.
procente[:k]	Selectează procentele asociate primelor k componente.
np.sum(procente[:k])	Calculează variația totală păstrată.
"""


def evaluare_k(k, medie, B, valori, vectori_C, X_val, y_val, y_train):

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    procente = variatie_explicata(valori)
    variatie = np.sum(procente[:k])

    corecte = 0

    start = time.perf_counter()

    for i in range(len(X_val)):
        z = proiectare_imagine_noua(X_val[i], medie, W)

        index, distante = recunoastere(Z, z)

        if y_train[index] == y_val[i]:
            corecte += 1

    stop = time.perf_counter()

    durata = stop - start

    acuratete = corecte / len(X_val) * 100

    return acuratete, variatie, durata


def comparare_componente(medie, B, valori, vectori_C, X_val, y_val, y_train):

    valori_k = [5, 10, 20, 40, 60, 80, 100, 150, 200]

    rezultate = []

    for k in valori_k:

        acuratete, variatie, durata = evaluare_k(
            k, medie, B, valori, vectori_C, X_val, y_val, y_train
        )

        rezultate.append(
            {"k": k, "acuratete": acuratete, "variatie": variatie, "durata": durata}
        )

    return rezultate


def afisare_rezultate(rezultate):

    print(f"{'k':>5} {'Acuratete':>12} " f"{'Variatie':>12} {'Timp (s)':>12}")

    for r in rezultate:
        print(
            f"{r['k']:5d} "
            f"{r['acuratete']:11.2f}% "
            f"{r['variatie']:11.2f}% "
            f"{r['durata']:12.4f}"
        )


"""
key=lambda r: ...	Stabilește criteriul după care comparăm elementele.
r["acuratete"]	Maximizează acuratețea.
-r["k"]	În caz de egalitate, preferă numărul mai mic de componente.s
"""


def determinare_k_optim(rezultate):

    optim = max(rezultate, key=lambda r: (r["acuratete"], -r["k"]))

    return optim


def reprezentare_grafica(rezultate):

    k = [r["k"] for r in rezultate]
    acuratete = [r["acuratete"] for r in rezultate]
    variatie = [r["variatie"] for r in rezultate]
    durata = [r["durata"] for r in rezultate]

    plt.figure()
    plt.plot(k, acuratete, marker="o")
    plt.xlabel("Numar componente")
    plt.ylabel("Acuratete (%)")
    plt.title("Acuratete in functie de k")
    plt.grid()

    plt.figure()
    plt.plot(k, variatie, marker="o")
    plt.xlabel("Numar componente")
    plt.ylabel("Variatie pastrata (%)")
    plt.title("Variatia explicata in functie de k")
    plt.grid()

    plt.figure()
    plt.plot(k, durata, marker="o")
    plt.xlabel("Numar componente")
    plt.ylabel("Timp (s)")
    plt.title("Timpul de clasificare in functie de k")
    plt.grid()

    plt.show()


if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = pregatire_date()

    medie, B, valori, vectori_C = construire_baza(X_train)

    rezultate = comparare_componente(medie, B, valori, vectori_C, X_val, y_val, y_train)

    afisare_rezultate(rezultate)

    optim = determinare_k_optim(rezultate)

    print("\nNumar optim de componente:", optim["k"])
    print("Acuratete validare:", optim["acuratete"], "%")
    print("Variatie pastrata:", optim["variatie"], "%")

    reprezentare_grafica(rezultate)
