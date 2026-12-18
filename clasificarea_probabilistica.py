import numpy as np

from eigenfaces import *

from evaluare_componente import pregatire_date, construire_baza

"""
np.linalg.norm()	Calculează distanța euclidiană în cazul diferenței dintre doi vectori.
np.array()	Transformă lista într-un array NumPy.
np.argsort()	Returnează indicii elementelor în ordinea crescătoare a valorilor.
"""


def cautare_vecini(Z, z, q):
    distante = []

    for i in range(Z.shape[1]):
        d = np.linalg.norm(Z[:, i] - z.flatten())
        distante.append(d)

    distante = np.array(distante)

    indici = np.argsort(distante)[:q]

    return indici, distante[indici]


"""
np.unique()	Returnează valorile distincte dintr-un array.
etichete_vecini == c	Creează un array de valori True și False.
np.sum()	Numără valorile True, deoarece True este interpretat numeric ca 1.
"""


def probabilitati_knn(Z, z, y_train, q):
    indici, distante = cautare_vecini(Z, z, q)

    etichete_vecini = y_train[indici]

    clase = np.unique(y_train)

    probabilitati = {}

    for c in clase:
        nr = np.sum(etichete_vecini == c)
        probabilitati[c] = nr / q

    return probabilitati


def probabilitati_knn_ponderat(Z, z, y_train, q):
    indici, distante = cautare_vecini(Z, z, q)

    etichete_vecini = y_train[indici]

    ponderi = 1 / (distante + 1e-10)

    clase = np.unique(y_train)

    probabilitati = {}

    for c in clase:
        suma = np.sum(ponderi[etichete_vecini == c])

        probabilitati[c] = suma / np.sum(ponderi)

    return probabilitati


"""
axis=1	Efectuează operația pe fiecare linie.
keepdims=True	Păstrează numărul de dimensiuni ale array-ului.
np.exp()	Calculează e^x pentru fiecare element.
"""

# sigmoida dar pt mai multe clase (suma probabilitatilor=1)


def softmax(scoruri):
    scoruri = scoruri - np.max(scoruri, axis=1, keepdims=True)

    exp = np.exp(scoruri)

    return exp / np.sum(exp, axis=1, keepdims=True)


"""
np.unique(..., return_inverse=True)	Returnează clasele distincte și indicii claselor asociate observațiilor.
np.eye()	Creează matricea identitate, utilizată aici pentru codificarea claselor (one-hot encoding).
np.zeros()	Creează un array inițializat cu zero.
X @ coef	Calculează scorurile claselor.
np.mean(..., axis=0)	Calculează media elementelor pe fiecare coloană.
"""

# regresie logistica: cauta p min al functiei facand pasi si calculand panta dupa fiecare pas
# functia= cross entry; panalizezaza modelul cand atribuie o probabilitate mica clasei corecte


def antrenare_logistica(Z, y_train, rata=0.1, iteratii=1500):

    X = Z.T

    clase, indici = np.unique(y_train, return_inverse=True)

    n, m = X.shape

    Y = np.eye(len(clase))[indici]

    coef = np.zeros((m, len(clase)))
    bias = np.zeros(len(clase))

    for i in range(iteratii):
        scoruri = X @ coef + bias

        P = softmax(scoruri)

        eroare = P - Y

        gradient_coef = X.T @ eroare / n

        gradient_bias = np.mean(eroare, axis=0)

        coef = coef - rata * gradient_coef

        bias = bias - rata * gradient_bias

    return coef, bias, clase


def probabilitati_logistica(z, coef, bias, clase):
    x = z.reshape(1, -1)

    scoruri = x @ coef + bias

    P = softmax(scoruri)[0]

    probabilitati = {}

    for i in range(len(clase)):
        probabilitati[clase[i]] = P[i]

    return probabilitati


def predictie_clasa(probabilitati):
    return max(probabilitati, key=probabilitati.get)


def evaluare_modele(X_val, y_val, medie, W, Z, y_train, coef, bias, clase, q):

    corecte_knn = 0
    corecte_ponderat = 0
    corecte_logistica = 0

    for i in range(len(X_val)):

        z = proiectare_imagine_noua(X_val[i], medie, W)

        p1 = probabilitati_knn(Z, z, y_train, q)

        p2 = probabilitati_knn_ponderat(Z, z, y_train, q)

        p3 = probabilitati_logistica(z, coef, bias, clase)

        if predictie_clasa(p1) == y_val[i]:
            corecte_knn += 1

        if predictie_clasa(p2) == y_val[i]:
            corecte_ponderat += 1

        if predictie_clasa(p3) == y_val[i]:
            corecte_logistica += 1

    n = len(X_val)

    return {
        "KNN": corecte_knn / n * 100,
        "KNN ponderat": corecte_ponderat / n * 100,
        "Regresie logistica": corecte_logistica / n * 100,
    }


if __name__ == "__main__":

    X_train, X_val, X_test, y_train, y_val, y_test = pregatire_date()

    medie, B, valori, vectori_C = construire_baza(X_train)

    k = 40
    q = 5

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    coef, bias, clase = antrenare_logistica(Z, y_train)

    rezultate = evaluare_modele(
        X_val, y_val, medie, W, Z, y_train, coef, bias, clase, q
    )

    for algoritm, acuratete in rezultate.items():
        print(f"{algoritm}: {acuratete:.2f}%")

    z = proiectare_imagine_noua(X_val[0], medie, W)

    p = probabilitati_logistica(z, coef, bias, clase)

    print("\nEticheta reala:", y_val[0])
    print("Eticheta prezisa:", predictie_clasa(p))
    print("Probabilitati:")

    for c, probabilitate in p.items():
        if probabilitate >= 0.01:
            print(f"Clasa {c}: {probabilitate:.2%}")
