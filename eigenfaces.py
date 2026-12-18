import numpy as np

"""
imagine.flatten()	Transformă o matrice într-un vector unidimensional,parcurgând elementele pe linii.
np.column_stack(vectori)	Construiește o matrice în care fiecare vector devine o coloană.
"""


def vectorizare(imagini):
    vectori = []

    for imagine in imagini:
        vectori.append(imagine.flatten())

    X = np.column_stack(vectori)

    return X


"""
np.mean(X, axis=1)	Calculează media elementelor de pe fiecare linie.
medie.reshape(-1, 1)	Transformă vectorul unidimensional într-un vector coloană. -1 permite calcularea automată a numărului de linii, iar 1 stabilește numărul de coloane.
"""


def calcul_medie(X):
    medie = np.mean(X, axis=1)
    return medie.reshape(-1, 1)


"""
X - medie	Scade vectorul mediu din fiecare coloană a matricei X.
"""


def centrare(X, medie):
    return X - medie


"""
B.shape	Returnează dimensiunile matricei sub forma unui tuplu (linii, coloane).
B.shape[1]	Returnează numărul de coloane, adică numărul imaginilor.
B.T	Returnează transpusa matricei B.
B @ B.T	Realizează înmulțirea matricială.
/ (n - 1)	Împarte fiecare element al matricei la n−1.
"""


def covarianta(B):
    n = B.shape[1]
    C = (B @ B.T) / (n - 1)
    return C


"""
np.linalg.eigh(C)	Calculează valorile proprii și vectorii proprii normalizați ai unei matrice simetrice reale. Vectorii sunt returnați pe coloane, iar valorile în ordine crescătoare.
np.argsort(valori)	Returnează indicii care ar ordona crescător valorile.
[::-1]	Inversează ordinea elementelor.
valori[indici]	Rearanjează valorile proprii în ordinea indicată.
vectori[:, indici]	Rearanjează coloanele matricei, păstrând corespondența dintre valorile și vectorii proprii.
"""


def descompunere_spectrala(C):
    valori, vectori = np.linalg.eigh(C)

    indici = np.argsort(valori)[::-1]

    valori = valori[indici]
    vectori = vectori[:, indici]

    return valori, vectori


"""
np.sum(valori)	Calculează suma tuturor valorilor proprii, adică variația totală.
valori / np.sum(valori)	Împarte fiecare valoare proprie la suma acestora.
* 100	Transformă proporțiile în procente.
"""


def variatie_explicata(valori):
    return valori / np.sum(valori) * 100


"""
vectori[:, :k]	Selectează toate liniile și primele k coloane ale matricei vectorilor proprii.
"""


def selectie_componente(vectori, k):
    return vectori[:, :k]


"""
W.T	Transpune matricea vectorilor proprii selectați.
W.T @ B	Calculează coordonatele fiecărei imagini în noua bază ortonormată.
"""


def proiectare(B, W):
    return W.T @ B


"""
imagine.flatten()	Transformă imaginea într-un vector unidimensional.
.reshape(-1, 1)	Transformă vectorul într-un vector coloană.
x - medie	Centrează imaginea folosind media calculată în etapa de antrenament.
W.T @ x_centrat	Calculează coordonatele imaginii noi în baza deja construită.
"""


def proiectare_imagine_noua(imagine, medie, W):
    x = imagine.flatten().reshape(-1, 1)
    x_centrat = x - medie
    z = W.T @ x_centrat

    return z


"""
Z.shape[1]	Returnează numărul imaginilor de antrenament.
Z[:, i]	Extrage coloana i, adică reprezentarea imaginii i în noua bază.
z.flatten()	Transformă vectorul coloană într-un vector unidimensional.
np.linalg.norm()	Calculează, în cazul unui vector și cu parametrii impliciți, norma euclidiană: sqrt{sum_(j x_j^2)}).
np.argmin(distante)	Returnează indexul primei valori minime din lista distanțelor.
"""


def recunoastere(Z, z):
    distante = []

    for i in range(Z.shape[1]):
        d = np.linalg.norm(Z[:, i] - z.flatten())
        distante.append(round(float(d), 4))

    index = np.argmin(distante)

    return index, distante


"""
"""


def matrice_gram(B):
    n = B.shape[1]
    L = (B.T @ B) / (n - 1)

    return L


"""
1e-10	Reprezintă 10^{-10}.
valori > prag	Creează un array de valori True și False.
valori[indici]	Păstrează doar valorile pentru care condiția este adevărată.
vectori[:, indici]	Păstrează coloanele corespunzătoare acelor valori.
"""


def eliminare_componente_nule(valori, vectori):
    prag = 1e-10 * valori[0]

    indici = valori > prag

    return valori[indici], vectori[:, indici]


"""
B @ vectori_L	Calculează produsele matriciale B * u_i
vectori_C[:, i]	Extrage vectorul propriu de pe coloana i.
np.linalg.norm()	Calculează norma euclidiană a vectorului.
/ norma	Normalizează vectorul, astfel încât să aibă lungimea 1.
"""

# algoritmul optimizat


def reconstruire_vectori(B, vectori_L):
    vectori_C = B @ vectori_L

    for i in range(vectori_C.shape[1]):
        norma = np.linalg.norm(vectori_C[:, i])

        vectori_C[:, i] = vectori_C[:, i] / norma

    return vectori_C
