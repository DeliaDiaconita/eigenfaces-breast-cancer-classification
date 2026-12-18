import numpy as np
import joblib

from pathlib import Path

from preprocesare_medicala import incarcare_date_medicale, preprocesare

from eigenfaces import selectie_componente, proiectare

from evaluare_componente import construire_baza

from clasificarea_probabilistica import softmax, cautare_vecini

from calibrare_probabilitati import calcul_log_loss

from model_medical import (
    proiectare_medicala,
    calcul_auc,
    calibrare_model,
    predictie_medicala,
    evaluare_medicala,
)

CALE_OPTIM = Path(__file__).parent / "model_medical_optimizat.pkl"


# ============================================================
# TEHNICA: Esantionare stratificata (Stratified Sampling)
#
# MOTIV:
# Avem nevoie de un set separat de validare pentru optimizarea
# hiperparametrilor, fara sa utilizam setul de testare.
# Baza de date medicala contine clase dezechilibrate.
#
# MODIFICARE:
# Extragem aleatoriu aproximativ 20% dintre observatiile
# fiecarei clase pentru validare, pastrand proportiile claselor.
# ============================================================


def impartire_validare(X, y):

    rng = np.random.default_rng(42)

    train = []
    val = []

    for c in np.unique(y):

        indici = np.where(y == c)[0]
        indici = rng.permutation(indici)

        n = round(len(indici) * 0.2)

        val.extend(indici[:n])
        train.extend(indici[n:])

    return X[train], X[val], y[train], y[val]


# ============================================================
# TEHNICI:
# 1. Regresie logistica ponderata (Class Weighting)
# 2. Regularizare L2 (L2 Regularization)
# 3. Rata de invatare bazata pe constanta Lipschitz
# 4. Corectarea probabilitatilor dupa ponderarea claselor
#
# MOTIV:
# Algoritmul initial identifica prea putine cazuri maligne,
# deoarece acestea reprezinta clasa minoritara.
# Coeficientii foarte mari pot favoriza supra-invatarea,
# iar rata de invatare era aleasa experimental.
#
# MODIFICARE:
# - Ponderam observatiile in functie de clasa lor.
# - Adaugam o penalizare L2 asupra coeficientilor.
# - Calculam rata de invatare utilizand valoarea proprie
#   maxima a matricei Gram ponderate.
# - Corectam termenul liber pentru a compensa efectul
#   ponderarii asupra probabilitatilor estimate.
# ============================================================


def antrenare_logistica_ponderata(Z, y, gamma=1, l2=0.01, iteratii=1500):

    X = Z.T

    n, m = X.shape

    clase = np.array([0, 1])

    Y = np.eye(2)[y.astype(int)]

    # Determinam numarul observatiilor din fiecare clasa.

    n0 = np.sum(y == 0)
    n1 = np.sum(y == 1)

    # Calculam ponderea clasei minoritare.
    # gamma controleaza intensitatea ponderarii.

    raport = (n0 / n1) ** gamma

    ponderi = np.where(y == 1, raport, 1.0)

    suma_ponderi = np.sum(ponderi)

    coef = np.zeros((m, 2))
    bias = np.zeros(2)

    # Extindem matricea pentru a include termenul liber.

    X_ext = np.column_stack([X, np.ones(n)])

    # Construim matricea Gram ponderata.

    G = (X_ext.T @ (X_ext * ponderi[:, None])) / suma_ponderi

    # Determinam valoarea proprie maxima.

    valoare_max = np.linalg.eigvalsh(G)[-1]

    # Alegem rata de invatare pe baza unei limite superioare
    # a curburii functiei de pierdere.

    rata = 1 / (0.5 * valoare_max + l2)

    for i in range(iteratii):

        scoruri = X @ coef + bias

        P = softmax(scoruri)

        # Ponderam eroarea fiecarei observatii.

        eroare = (P - Y) * ponderi[:, None]

        # Adaugam regularizarea L2 in gradientul coeficientilor.
        # Termenul liber nu este regularizat.

        gradient_coef = X.T @ eroare / suma_ponderi + l2 * coef

        gradient_bias = np.sum(eroare, axis=0) / suma_ponderi

        coef -= rata * gradient_coef

        bias -= rata * gradient_bias

    # Corectie logaritmica a termenului liber pentru a compensa
    # modificarea ponderilor relative ale claselor.
    # Corectia nu garanteaza calibrarea perfecta a probabilitatilor.

    bias[1] -= np.log(raport)

    return coef, bias, clase


# ============================================================
# TEHNICA: Precalculare si reutilizare (Precomputation)
#
# MOTIV:
# In optimizarea KNN testam numeroase combinatii de parametri.
# Recalcularea distantelor pentru fiecare combinatie ar
# genera operatii repetitive si un timp de executie mai mare.
#
# MODIFICARE:
# Calculam o singura data cei mai apropiati max_q vecini
# pentru fiecare imagine, la o configuratie PCA data.
# Retinem distantele si etichetele acestora pentru reutilizare.
# ============================================================


def pregatire_vecini(Z, Z_noi, y_train, max_q=15):

    etichete = []
    distante = []

    for z in Z_noi.T:

        indici, d = cautare_vecini(Z, z, max_q)

        etichete.append(y_train[indici])
        distante.append(d)

    return np.array(etichete), np.array(distante)


# ============================================================
# TEHNICI:
# 1. KNN ponderat prin inversul distantei
#    (Inverse Distance Weighting)
# 2. Netezirea probabilitatilor folosind probabilitatea a priori
#    (Prior-based Probability Smoothing)
#
# MOTIV:
# KNN putea atribui probabilitati extreme de 0% sau 100%.
# In cazul unei clasificari gresite, aceste probabilitati
# determinau valori foarte mari pentru Log Loss.
#
# MODIFICARE:
# Ponderam vecinii in functie de distanta, apoi combinam
# probabilitatea KNN cu proportia clasei maligne din
# setul de antrenament.
#
# Formula:
# p_nou = (q * p_KNN + beta * prior) / (q + beta)
#
# beta controleaza intensitatea netezirii.
# ============================================================


def knn_netezit(etichete, distante, prior, q, alfa, beta):

    E = etichete[:, :q]
    D = distante[:, :q]

    # Vecinii apropiati primesc ponderi mai mari.
    # Constanta 1e-10 evita impartirea la zero.

    ponderi = 1 / (D + 1e-10) ** alfa

    # Calculam probabilitatea ponderata de malignitate.

    p = np.sum(ponderi * E, axis=1) / np.sum(ponderi, axis=1)

    # Aplicam netezirea probabilitatilor.

    p = (q * p + beta * prior) / (q + beta)

    return np.column_stack([1 - p, p])


# ============================================================
# TEHNICI:
# 1. Matricea de confuzie (Confusion Matrix)
# 2. Acuratete echilibrata (Balanced Accuracy)
# 3. Clasificare pe baza unui prag variabil
#
# MOTIV:
# Acuratetea simpla poate fi inselatoare atunci cand
# majoritatea observatiilor apartin unei singure clase.
# Pragul standard de 0.5 poate conduce la o sensibilitate mica.
#
# MODIFICARE:
# Permitem utilizarea unui prag variabil de clasificare.
# Calculam sensibilitatea, specificitatea si media acestora,
# acordand importanta egala performantei celor doua clase.
# ============================================================


def indicatori_prag(P, y, prag):

    predictii = (P[:, 1] >= prag).astype(int)

    tp = np.sum((predictii == 1) & (y == 1))
    tn = np.sum((predictii == 0) & (y == 0))

    fp = np.sum((predictii == 1) & (y == 0))
    fn = np.sum((predictii == 0) & (y == 1))

    # Proportia cazurilor maligne identificate corect.

    sensibilitate = tp / (tp + fn)

    # Proportia cazurilor non-maligne identificate corect.

    specificitate = tn / (tn + fp)

    acuratete = (tp + tn) / len(y)

    # Acordam importanta egala celor doua clase.

    balanced = (sensibilitate + specificitate) / 2

    return {
        "Acuratete": acuratete,
        "Sensibilitate": sensibilitate,
        "Specificitate": specificitate,
        "Balanced Accuracy": balanced,
        "TP": tp,
        "TN": tn,
        "FP": fp,
        "FN": fn,
    }


# ============================================================
# TEHNICA: Optimizarea pragului decizional
#          (Decision Threshold Optimization)
#
# MOTIV:
# Pragul standard de 0.5 conducea la un numar mare
# de cazuri maligne clasificate ca fiind non-maligne.
#
# MODIFICARE:
# Testam exhaustiv 81 de praguri intre 0.1 si 0.9.
# Selectam pragul care maximizeaza Balanced Accuracy.
# Aceasta optimizare este echivalenta cu maximizarea
# indicelui Youden pe grila de praguri analizata.
#
# In caz de egalitate, preferam:
# 1. Sensibilitatea mai mare.
# 2. Pragul mai apropiat de 0.5.
#
# Optimizarea se realizeaza pe setul de validare.
# ============================================================


def determinare_prag(P, y):

    praguri = np.linspace(0.1, 0.9, 81)

    rezultate = []

    for prag in praguri:

        r = indicatori_prag(P, y, prag)

        r["prag"] = prag

        rezultate.append(r)

    optim = max(
        rezultate,
        key=lambda r: (
            r["Balanced Accuracy"],
            r["Sensibilitate"],
            -abs(r["prag"] - 0.5),
        ),
    )

    return optim["prag"]


# ============================================================
# TEHNICA: Optimizare lexicografica multicriteriala
#          (Lexicographic Optimization)
#
# MOTIV:
# Acuratetea depinde de pragul de clasificare si de
# distributia claselor. Dorim sa evaluam atat capacitatea
# de diferentiere a claselor, cat si probabilitatile estimate.
#
# MODIFICARE:
# Utilizam doua criterii de selectie, in ordinea prioritatii:
# 1. Maximizarea ROC-AUC.
# 2. Minimizarea Log Loss, in caz de egalitate.
#
# Returnam Log Loss cu semn negativ pentru ca ambele
# criterii sa poata fi comparate prin maximizare.
# ============================================================


def scor_selectie(P, y):

    auc = calcul_auc(P, y)

    loss = calcul_log_loss(P, y, np.array([0, 1]))

    return auc, -loss


# ============================================================
# TEHNICI:
# 1. Cautare exhaustiva a hiperparametrilor (Grid Search)
# 2. Selectarea dimensionalitatii PCA
# 3. Reutilizarea calculelor matriciale
#
# MOTIV:
# Hiperparametrii determinati initial pe imagini faciale
# nu sunt neaparat potriviti pentru imaginile medicale.
#
# MODIFICARE:
# Testam sistematic combinatii de hiperparametri pentru
# regresia logistica si KNN.
#
# Regresie logistica:
# - k: numarul componentelor principale
# - gamma: intensitatea ponderarii claselor
# - l2: intensitatea regularizarii
#
# KNN:
# - k: numarul componentelor principale
# - q: numarul vecinilor
# - alfa: exponentul ponderarii distantelor
# - beta: intensitatea netezirii probabilitatilor
#
# Testam 27 de configuratii pentru regresia logistica
# si 108 configuratii pentru KNN.
#
# Pentru eficienta, reutilizam descompunerea spectrala
# si distantele calculate pentru fiecare configuratie PCA.
# ============================================================


def optimizare_modele(X_train, y_train, X_val, y_val):

    # Construim baza PCA exclusiv din datele de antrenament.
    # Descompunerea spectrala este calculata o singura data.

    medie, B, valori, vectori_C = construire_baza(X_train)

    optim_log = None
    optim_knn = None

    # Probabilitatea a priori a clasei maligne.

    prior = np.mean(y_train)

    for k in [20, 40, 80]:

        W = selectie_componente(vectori_C, k)

        Z = proiectare(B, W)

        baza = {"medie": medie, "W": W, "Z": Z, "y_train": y_train}

        Z_val = proiectare_medicala(baza, X_val)

        # REGRESIE LOGISTICA
        # Testam toate combinatiile de ponderare si regularizare.

        for gamma in [0, 0.5, 1]:

            for l2 in [0, 0.01, 0.1]:

                coef, bias, clase = antrenare_logistica_ponderata(Z, y_train, gamma, l2)

                P = softmax(Z_val.T @ coef + bias)

                scor = scor_selectie(P, y_val)

                # Retinem configuratia cu cel mai bun scor
                # obtinut pe setul de validare.

                if optim_log is None or scor > optim_log["scor"]:

                    optim_log = {
                        "k": k,
                        "gamma": gamma,
                        "l2": l2,
                        "scor": scor,
                        "model": {**baza, "coef": coef, "bias": bias, "clase": clase},
                    }

        # KNN
        # Calculam vecinii o singura data pentru valoarea curenta a lui k.

        E, D = pregatire_vecini(Z, Z_val, y_train)

        for q in [3, 5, 9, 15]:

            for alfa in [0, 1, 3]:

                for beta in [0.5, 1, 2]:

                    P = knn_netezit(E, D, prior, q, alfa, beta)

                    scor = scor_selectie(P, y_val)

                    if optim_knn is None or scor > optim_knn["scor"]:

                        optim_knn = {
                            "k": k,
                            "q": q,
                            "alfa": alfa,
                            "beta": beta,
                            "scor": scor,
                            "model": baza,
                        }

        print("Finalizat k =", k, flush=True)

    return optim_log, optim_knn


# ============================================================
# TEHNICA: Inferenta folosind KNN optimizat
#
# MOTIV:
# Dupa identificarea hiperparametrilor optimi, avem nevoie
# de o metoda care sa aplice modelul pe imagini necunoscute,
# fara sa repetam procesul de optimizare.
#
# MODIFICARE:
# Proiectam imaginile noi in spatiul PCA deja construit,
# identificam vecinii si calculam probabilitatile utilizand
# hiperparametrii optimi pentru ponderare si netezire.
# ============================================================


def predictie_knn_optimizat(config, X):

    model = config["model"]

    Z_noi = proiectare_medicala(model, X)

    E, D = pregatire_vecini(model["Z"], Z_noi, model["y_train"])

    prior = np.mean(model["y_train"])

    return knn_netezit(E, D, prior, config["q"], config["alfa"], config["beta"])


# ============================================================
# TEHNICA: Evaluare probabilistica si decizionala
#
# MOTIV:
# Functia initiala de evaluare utiliza clasificarea prin
# probabilitatea maxima, echivalenta in general cu pragul 0.5.
# Dorim sa evaluam si performanta la alte praguri.
#
# MODIFICARE:
# Pastram indicatorii probabilistici calculati anterior:
# ROC-AUC, Log Loss, Brier Score si ECE bazat pe clasa
# cu probabilitatea maxima.
#
# Recalculam indicatorii dependenti de prag:
# acuratete, sensibilitate, specificitate, Balanced Accuracy
# si elementele matricei de confuzie.
#
# Astfel, separam calitatea probabilitatilor estimate
# de performanta regulii decizionale.
# ============================================================


def evaluare_cu_prag(P, y, prag):

    rezultate = evaluare_medicala(P, y)

    rezultate.update(indicatori_prag(P, y, prag))

    rezultate["Prag"] = prag

    return rezultate


# ============================================================
# PROGRAMUL PRINCIPAL
#
# ETAPE:
# 1. Incarcarea si preprocesarea datelor.
# 2. Separarea datelor de antrenament si validare.
# 3. Optimizarea hiperparametrilor.
# 4. Calibrarea regresiei logistice.
# 5. Optimizarea pragurilor de clasificare.
# 6. Evaluarea modelelor pe setul de testare.
# 7. Salvarea modelelor si parametrilor optimi.
#
# Seturile de date au roluri diferite:
# - Antrenament: calcularea coeficientilor si bazei PCA.
# - Validare: optimizarea hiperparametrilor si pragurilor.
# - Calibrare: determinarea temperaturii optime.
# - Testare: evaluarea performantei modelelor.
#
# Rezultatele raman exploratorii, deoarece setul BreastMNIST
# de testare a fost utilizat si in experimentele anterioare.
# ============================================================

if __name__ == "__main__":

    X_train, X_cal, X_test, y_train, y_cal, y_test = incarcare_date_medicale()

    X_train = preprocesare(X_train)
    X_cal = preprocesare(X_cal)
    X_test = preprocesare(X_test)

    # Construim un set de validare separat.

    X_fit, X_val, y_fit, y_val = impartire_validare(X_train, y_train)

    # Determinam configuratiile optime pentru ambii clasificatori.

    optim_log, optim_knn = optimizare_modele(X_fit, y_fit, X_val, y_val)

    print("\nPARAMETRI LOGISTICA:")

    for cheie in ["k", "gamma", "l2"]:
        print(cheie, ":", optim_log[cheie])

    print("\nPARAMETRI KNN:")

    for cheie in ["k", "q", "alfa", "beta"]:
        print(cheie, ":", optim_knn[cheie])

    # CALIBRAREA REGRESIEI LOGISTICE
    #
    # Tehnica: Temperature Scaling.
    # Ajustam probabilitatile prin impartirea scorurilor
    # la temperatura optima, determinata prin minimizarea
    # Log Loss pe setul de calibrare.

    model = optim_log["model"]

    T = calibrare_model(model, X_cal, y_cal)

    print("\nTemperatura:", round(T, 4))

    # DETERMINAREA PRAGURILOR
    #
    # Maximizam Balanced Accuracy pe setul de validare,
    # separat pentru fiecare clasificator.

    P_val_log = predictie_medicala(model, X_val, T)

    P_val_knn = predictie_knn_optimizat(optim_knn, X_val)

    prag_log = determinare_prag(P_val_log, y_val)

    prag_knn = determinare_prag(P_val_knn, y_val)

    # EVALUAREA PE TEST
    #
    # Comparam performanta fiecarui clasificator la pragul
    # standard de 0.5 si la pragul optimizat.

    P_log = predictie_medicala(model, X_test, T)

    P_knn = predictie_knn_optimizat(optim_knn, X_test)

    rezultate = {
        "Logistica - prag 0.5": evaluare_cu_prag(P_log, y_test, 0.5),
        "Logistica - prag optimizat": evaluare_cu_prag(P_log, y_test, prag_log),
        "KNN - prag 0.5": evaluare_cu_prag(P_knn, y_test, 0.5),
        "KNN - prag optimizat": evaluare_cu_prag(P_knn, y_test, prag_knn),
    }

    for nume, indicatori in rezultate.items():

        print("\n", nume)

        for indicator, valoare in indicatori.items():
            print(f"{indicator}: {valoare:.4f}")

    # SALVAREA MODELELOR
    #
    # Salvam baza PCA, clasificatorii, hiperparametrii,
    # temperatura si pragurile optime pentru a le utiliza
    # ulterior in aplicatia Streamlit, fara reantrenare.

    joblib.dump(
        {
            "model": model,
            "temperatura": T,
            "prag": prag_log,
            "knn": optim_knn,
            "prag_knn": prag_knn,
        },
        CALE_OPTIM,
    )

    print("\nModel optimizat salvat cu succes.")
