import numpy as np
import matplotlib.pyplot as plt

from sklearn.datasets import fetch_olivetti_faces
from sklearn.model_selection import train_test_split

from eigenfaces import (
    vectorizare,
    calcul_medie,
    centrare,
    matrice_gram,
    descompunere_spectrala,
    eliminare_componente_nule,
    reconstruire_vectori,
    variatie_explicata,
    selectie_componente,
    proiectare,
    proiectare_imagine_noua,
    recunoastere,
)

"""
fetch_olivetti_faces()	Descarcă și încarcă baza de date.
date.images	Extrage matricele imaginilor.
date.target	Extrage etichetele numerice ale imaginilor.
.astype(np.float64)	Convertește valorile într-un format numeric cu precizie mai mare.
"""


def incarcare_date():
    date = fetch_olivetti_faces()

    imagini = date.images.astype(np.float64)
    etichete = date.target

    return imagini, etichete


imagini, etichete = incarcare_date()

print(imagini.shape)
print(etichete.shape)
"""
test_size=0.2	Rezervă 20% dintre imagini pentru testare.
random_state=42	Asigură aceeași împărțire la fiecare rulare.
stratify=etichete	Păstrează proporțiile claselor în ambele seturi.
"""


def impartire_date(imagini, etichete):
    return train_test_split(
        imagini, etichete, test_size=0.2, random_state=42, stratify=etichete
    )


imagini_train, imagini_test, y_train, y_test = impartire_date(imagini, etichete)

print(imagini_train.shape)
print(imagini_test.shape)


def antrenare(imagini_train, k):
    X = vectorizare(imagini_train)
    medie = calcul_medie(X)
    B = centrare(X, medie)

    L = matrice_gram(B)

    valori, vectori_L = descompunere_spectrala(L)

    valori, vectori_L = eliminare_componente_nule(valori, vectori_L)

    vectori_C = reconstruire_vectori(B, vectori_L)

    W = selectie_componente(vectori_C, k)

    Z = proiectare(B, W)

    return medie, W, Z, valori


k = 60

medie, W, Z, valori = antrenare(imagini_train, k)

print("Dimensiune medie:", medie.shape)
print("Dimensiune W:", W.shape)
print("Dimensiune Z:", Z.shape)

procente = variatie_explicata(valori)

procent_pastrat = np.sum(procente[:k])

print("Variatie pastrata:", round(procent_pastrat, 2), "%")

"""
W[:, i]	Extrage vectorul propriu i.
.reshape(64, 64)	Transformă vectorul într-o matrice de pixeli.
plt.figure()	Creează o figură.
plt.subplot()	Împarte figura în mai multe zone.
plt.imshow()	Afișează matricea sub formă de imagine.
cmap="gray"	Utilizează tonuri de gri.
plt.axis("off")	Ascunde axele.
plt.tight_layout()	Ajustează spațierea imaginilor.
plt.show()	Afișează figura.
"""


def afisare_eigenfaces(W, nr=10):
    plt.figure(figsize=(12, 5))

    for i in range(nr):
        plt.subplot(2, 5, i + 1)

        imagine = W[:, i].reshape(64, 64)

        plt.imshow(imagine, cmap="gray")
        plt.title(f"Eigenface {i + 1}")
        plt.axis("off")

    plt.tight_layout()
    plt.show()


afisare_eigenfaces(W)


def clasificare(imagine, medie, W, Z, y_train):
    z = proiectare_imagine_noua(imagine, medie, W)

    index, distante = recunoastere(Z, z)

    return y_train[index]


predictie = clasificare(imagini_test[0], medie, W, Z, y_train)

print("Eticheta reala:", y_test[0])
print("Eticheta prezisa:", predictie)


def evaluare(imagini_test, y_test, medie, W, Z, y_train):
    corecte = 0

    for i in range(len(imagini_test)):
        predictie = clasificare(imagini_test[i], medie, W, Z, y_train)

        if predictie == y_test[i]:
            corecte += 1

    acuratete = corecte / len(imagini_test) * 100

    return acuratete


acuratete = evaluare(imagini_test, y_test, medie, W, Z, y_train)

print("Acuratete:", round(acuratete, 2), "%")
