import numpy as np
from eigenfaces import *

A1 = np.array([[4, 0], [4, 0]])
A2 = np.array([[0, 4], [0, 4]])
A3 = np.array([[3, 3], [1, 1]])
A4 = np.array([[1, 1], [3, 3]])

imagini = [A1, A2, A3, A4]

X = vectorizare(imagini)
print(X)

medie = calcul_medie(X)
print(medie)

B = centrare(X, medie)
print(B)

C = covarianta(B)
print(C)
valori, vectori = descompunere_spectrala(C)

print(np.round(valori, 10))
print(vectori)

procente = variatie_explicata(valori)
print(np.round(procente, 2))

k = 2

W = selectie_componente(vectori, k)
print(W)

Z = proiectare(B, W)
print(Z)

A5 = np.array([[3, 1], [3, 1]])

z = proiectare_imagine_noua(A5, medie, W)
print(z)

index, distante = recunoastere(Z, z)

print("Distante:", distante)
print("Imaginea cea mai apropiata:", index + 1)

L = matrice_gram(B)
print(L)

valori_L, vectori_L = descompunere_spectrala(L)

print(valori_L)
print(vectori_L)

valori_L, vectori_L = eliminare_componente_nule(valori_L, vectori_L)

print(valori_L)
vectori_C = reconstruire_vectori(B, vectori_L)

print(vectori_C)

W_opt = selectie_componente(vectori_C, 2)

Z_opt = proiectare(B, W_opt)

z_opt = proiectare_imagine_noua(A5, medie, W_opt)

index, distante = recunoastere(Z_opt, z_opt)

print("Distante:", [round(float(d), 4) for d in distante])
print("Imaginea cea mai apropiata:", index + 1)
