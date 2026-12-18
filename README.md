# Eigenfaces — Breast Cancer Classification

Proiect academic de matematică aplicată, bazat pe algoritmul **Eigenfaces** și pe analiza componentelor principale (PCA). Obiectivul este dezvoltarea unui algoritm de clasificare probabilistică a imaginilor, pornind de la recunoașterea facială și extinzând principiile matematice către analiza imaginilor medicale.

Obiectivul medical al proiectului este clasificarea imaginilor ecografice mamare în două categorii: malign și benign. Pentru antrenarea și evaluarea algoritmilor utilizăm baza de date BreastMNIST.

## Obiective

- Implementarea algoritmului Eigenfaces prin operații de algebră liniară.
- Reducerea dimensionalității prin PCA și optimizarea calculului vectorilor proprii.
- Implementarea clasificatorilor KNN, KNN ponderat și regresie logistică.
- Estimarea și calibrarea probabilităților de apartenență la clase.
- Adaptarea modelelor la date medicale dezechilibrate și evaluarea performanței lor.

Algoritmii de PCA, clasificare, optimizare și calibrare sunt construiți în Python, folosind NumPy pentru operațiile numerice și de algebră liniară, inclusiv descompunerea spectrală. Scikit-learn este utilizat în faza I pentru încărcarea și împărțirea datelor, nu pentru implementarea acestor algoritmi.

## Faza I — Fundamentarea matematică: Eigenfaces

### 1. Analiza componentelor principale (PCA)

Fiecare imagine este transformată într-un vector coloană $x_i \in \mathbb{R}^m$, unde $m$ este numărul pixelilor. Pentru $n$ imagini de antrenament, calculăm imaginea medie și matricea imaginilor centrate:

$$
\mu=\frac{1}{n}\sum_{i=1}^{n} x_i,\qquad
B=[x_1-\mu\;\;\cdots\;\;x_n-\mu].
$$

Matricea de covarianță descrie variația comună a intensităților pixelilor:

$$
C=\frac{BB^T}{n-1}.
$$

Vectorii proprii ai matricei $C$ reprezintă direcțiile principale de variație ale imaginilor (Eigenfaces), iar valorile proprii asociate cuantifică dispersia pe fiecare direcție.

Când numărul de pixeli este mult mai mare decât numărul imaginilor, calculăm vectorii proprii prin matricea Gram, de dimensiune $n\times n$, în loc de $m\times m$:

$$
L=\frac{B^TB}{n-1},\qquad
Lu_i=\lambda_i u_i
\quad\Longrightarrow\quad
v_i=\frac{Bu_i}{\lVert Bu_i\rVert_2},\quad \lambda_i>0.
$$

Păstrăm primii $k$ vectori proprii, ordonați descrescător după valorile proprii, și construim baza ortonormată $W$. Reprezentarea redusă a unei imagini devine:

$$
z=W^T(x-\mu).
$$

Proporția variației păstrate este dată de:

$$
r_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{i=1}^{m}\lambda_i}.
$$

Astfel, imaginile pot fi comparate într-un spațiu cu mult mai puține dimensiuni.

### 2. Clasificarea probabilistică

**K-Nearest Neighbors (KNN)** — identifică cei mai apropiați $q$ vecini prin distanța euclidiană în spațiul PCA. Probabilitatea estimată pentru o clasă este proporția vecinilor care îi aparțin.

**KNN ponderat** — acordă o importanță mai mare vecinilor apropiați. Pentru o clasă $c$:

$$
w_i=\frac{1}{(d_i+\varepsilon)^\alpha},\qquad
\hat p_c=\frac{\sum_{i=1}^{q}w_i\,\mathbf{1}_{\{y_i=c\}}}{\sum_{i=1}^{q}w_i}.
$$

Parametrul $\alpha$ controlează influența distanțelor; pentru $\alpha=0$ obținem KNN simplu.

**Regresia logistică multiclasa** — calculează scorurile claselor prin combinații liniare ale caracteristicilor PCA și le transformă în probabilități prin Softmax:

$$
s_c=\theta_c^Tz+b_c,\qquad
p_c=\frac{e^{s_c}}{\sum_j e^{s_j}}.
$$

Coeficienții sunt determinați prin Gradient Descent, minimizând funcția Cross-Entropy:

$$
J=-\frac{1}{n}\sum_{i=1}^{n}\ln p_{i,y_i},\qquad
\Theta\leftarrow\Theta-\eta\nabla_{\Theta}J.
$$

### 3. Calibrarea probabilităților

Folosim **Temperature Scaling** pentru a ajusta încrederea modelului logistic fără a schimba ordinea scorurilor claselor:

$$
p_c(T)=\frac{e^{s_c/T}}{\sum_j e^{s_j/T}},\qquad T>0.
$$

Temperatura este aleasă prin minimizarea Log Loss pe un set separat de calibrare. Folosim trei indicatori, pentru care valorile mai mici sunt preferabile:

- **Log Loss**: penalizează probabilitățile mici atribuite claselor reale (aceeași formulă ca Cross-Entropy).
- **Brier Score**: măsoară eroarea pătratică a distribuției estimate, $BS=\frac{1}{n}\sum_i\sum_c(p_{ic}-y_{ic})^2$.
- **ECE**: măsoară diferența medie ponderată dintre încrederea modelului și acuratețea observată în intervalele de încredere, $ECE=\sum_j\frac{n_j}{n}|acc_j-conf_j|$.

### 4. Rezultate pe Olivetti Faces

Baza de date conține 400 de imagini de 64 × 64 pixeli, aparținând unui număr de 40 de persoane.

| Experiment | Rezultat |
|---|---:|
| Eigenfaces, 60 componente (testare 80 imagini) | 92,50% acuratețe |
| Eigenfaces, 40 componente (validare 80 imagini) | 93,75% acuratețe |
| Variație păstrată pentru 40 componente | 86,40% |
| Reducerea dimensionalității (4.096 → 40) | 99,02% |
| KNN ponderat optimizat ($q=5$, $\alpha=3$) | 93,75% acuratețe pe validare |
| Regresie logistică optimizată ($\eta=0,05$, 1.500 iterații) | 91,25% acuratețe pe validare |

Într-un experiment separat de calibrare a regresiei logistice, cu o nouă împărțire a datelor, temperatura optimă a fost $T=0,4786$.

| Indicator | Înainte | După calibrare |
|---|---:|---:|
| Acuratețe | 96,25% | 96,25% |
| Log Loss | 0,2521 | 0,1071 |
| Brier Score (multiclasa) | 0,0866 | 0,0578 |
| ECE | 0,1371 | 0,0379 |

Rezultatele celor două experimente cu împărțiri diferite nu reprezintă comparații directe. Experimentul arată că reducerea dimensionalității și calibrarea sunt utile pe datele faciale utilizate.

## Faza II — Clasificarea imaginilor ecografice mamare

Utilizăm **BreastMNIST**, un set de 780 de imagini ecografice mamare în tonuri de gri, la rezoluția de 64 × 64. Problema este binară: clasa 0 — normal/benign, clasa 1 — malign. PCA și clasificatorii implementați în faza I sunt reutilizați, cu următoarele adaptări matematice.

| Tehnică | Motivație și adaptare |
|---|---|
| Regresie logistică ponderată | Compensarea dezechilibrului claselor prin ponderarea observațiilor maligne: $w_1=(n_0/n_1)^\gamma$, cu $w_0=1$. |
| Regularizare L2 | Penalizarea coeficienților mari prin adăugarea termenului $\frac{\lambda}{2}\lVert\Theta\rVert_F^2$ la funcția de pierdere. |
| Rată de învățare bazată pe curbura funcției | Alegerea pasului Gradient Descent folosind valoarea proprie maximă a matricei Gram ponderate și extinse. |
| Corecția termenului liber | Compensarea aproximativă a efectului ponderării claselor prin $b_1\leftarrow b_1-\ln(w_1)$. |
| Netezirea probabilităților KNN | Evitarea valorilor extreme prin combinarea probabilității KNN cu probabilitatea a priori $\pi$ a malignității din antrenament. |
| Grid Search propriu | Testarea a 135 de configurații ale PCA și clasificatorilor. Selectarea prin maximizarea ROC-AUC și, în caz de egalitate, minimizarea Log Loss. |
| Optimizarea pragului decizional | Selectarea pragului care maximizează Balanced Accuracy pe setul de validare. |

În regresia logistică ponderată, funcția de pierdere devine:

$$
J=-\frac{\sum_i w_{y_i}\ln p_{i,y_i}}{\sum_i w_{y_i}}
+\frac{\lambda}{2}\lVert\Theta\rVert_F^2.
$$

Rata de învățare este calculată ca $\eta=1/(0,5\lambda_{\max}(G)+\lambda)$, unde $G$ este matricea Gram ponderată a caracteristicilor PCA extinse cu termenul liber.

Pentru KNN am obținut probabilitatea netezită:

$$
p_{final}=\frac{q\,p_{KNN}+\beta\pi}{q+\beta}.
$$

Pentru clasificare, folosim un prag $\tau$ astfel încât $\hat y=1$ dacă $p_{final}\geq\tau$. Reducerea pragului poate crește sensibilitatea în detrimentul specificității.

Criteriul de alegere a pragului acordă importanță egală celor două clase:

$$
\mathrm{Balanced\ Accuracy}=\frac{\mathrm{Sensibilitate}+\mathrm{Specificitate}}{2}.
$$

### Configurațiile selectate pe validare

| Parametru | Regresie logistică | KNN ponderat |
|---|---:|---:|
| Componente PCA ($k$) | 40 | 40 |
| Exponentul ponderării claselor ($\gamma$) | 1 | — |
| Regularizare L2 ($\lambda$) | 0 | — |
| Număr de vecini ($q$) | — | 15 |
| Exponentul distanței ($\alpha$) | — | 3 |
| Netezire ($\beta$) | — | 0,5 |
| Temperatura ($T$) | 1,2589 | — |
| Prag optimizat | 0,33 | 0,17 |

### Rezultate pe BreastMNIST

Evaluarea folosește setul oficial de testare (156 de imagini, dintre care 42 maligne).

| Indicator | Logistică inițială calibrată | Logistică optimizată (prag 0,33) | KNN optimizat (prag 0,50) | KNN optimizat (prag 0,17) |
|---|---:|---:|---:|---:|
| Acuratețe | 78,21% | 76,28% | **81,41%** | 67,95% |
| Sensibilitate | 38,10% | 54,76% | 42,86% | **83,33%** |
| Specificitate | 92,98% | 84,21% | **95,61%** | 62,28% |
| Balanced Accuracy | 65,54% | 69,49% | 69,24% | **72,81%** |
| ROC-AUC | 0,7905 | 0,7995 | **0,8260** | **0,8260** |
| Log Loss ↓ | 0,4823 | 0,4803 | **0,4680** | **0,4680** |
| Brier Score (binar) ↓ | 0,1532 | 0,1535 | **0,1376** | **0,1376** |
| ECE ↓ | 0,0707 | 0,0469 | **0,0320** | **0,0320** |
| Fals negative | 26 | 19 | 24 | **7** |

KNN optimizat, la pragul 0,17, identifică 35 dintre cele 42 de imagini maligne. Față de regresia logistică inițială calibrată, numărul de fals negative scade de la 26 la 7, însă fals pozitivele cresc de la 8 la 43. Pragul nu modifică probabilitățile, motiv pentru care ROC-AUC, Log Loss, Brier Score și ECE (bazat pe clasa cu probabilitate maximă) rămân identice pentru cele două praguri KNN.

## Structura proiectului

| Fișier | Rol |
|---|---|
| `eigenfaces.py` | PCA și optimizarea prin matricea Gram |
| `demo_sintetic.py` | Verificarea matematică pe imagini sintetice |
| `test_eigenfaces.py` | Recunoașterea facială pe date reale |
| `evaluare_componente.py` | Analiza numărului de componente PCA |
| `clasificarea_probabilistica.py` | KNN, Softmax și regresie logistică |
| `optimizare_clasificatori.py` | Optimizarea hiperparametrilor |
| `calibrare_probabilitati.py` | Temperature Scaling, Brier Score, ECE |
| `preprocesare_medicala.py` | Încărcarea și pregătirea datelor medicale |
| `model_medical.py` | Antrenarea și evaluarea modelelor medicale inițiale |
| `optimizare_medicala.py` | Adaptările matematice și optimizarea modelelor medicale |

## Rulare

Instalează dependențele necesare experimentelor:

```bash
python -m pip install numpy matplotlib scikit-learn joblib
```

Descarcă [BreastMNIST 64 × 64](https://zenodo.org/records/10519652/files/breastmnist_64.npz?download=1) și salvează fișierul în `data/breastmnist_64.npz`.

```bash
python demo_sintetic.py
python test_eigenfaces.py
python evaluare_componente.py
python clasificarea_probabilistica.py
python optimizare_clasificatori.py
python calibrare_probabilitati.py
python preprocesare_medicala.py
python model_medical.py
python optimizare_medicala.py
```

## Concluzii și limite

Proiectul demonstrează cum conceptele de algebră liniară, statistică, probabilități și optimizare pot fi combinate într-un algoritm de clasificare a imaginilor. Reducerea dimensionalității nu garantează automat separarea claselor, iar acuratețea singură nu este suficientă pentru evaluarea unui clasificator pe date dezechilibrate.

Rezultatele medicale sunt **exploratorii**: setul de testare BreastMNIST a fost utilizat în experimente succesive, iar separarea la nivel de pacient nu a fost verificată independent. Pentru evaluarea capacității de generalizare a modelului la imagini ecografice mamare din alte surse sunt necesare seturi de date independente. Modelul și pragurile prezentate nu sunt validate pentru diagnostic clinic.

## Referințe

- Turk, M., & Pentland, A. (1991). [Eigenfaces for Recognition](https://www.media.mit.edu/publications/eigenfaces-for-recognition-2/). *Journal of Cognitive Neuroscience*, 3(1), 71–86.
- [Olivetti Faces — Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html)
- [MedMNIST / BreastMNIST](https://medmnist.com/) — baza de date utilizată pentru demonstrația medicală.
