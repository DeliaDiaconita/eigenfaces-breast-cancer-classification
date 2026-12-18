# Eigenfaces — Breast Cancer Classification

Cum putem folosi matematica din spatele recunoașterii faciale pentru a analiza imagini medicale?

Am pornit de la algoritmul **Eigenfaces**, care identifică principalele diferențe dintre fotografiile faciale. Am adaptat apoi această idee pentru a clasifica imagini ecografice mamare din baza de date **BreastMNIST**: imagini maligne și imagini normale sau benigne.

Scopul nu este doar să obțin o clasificare, ci și să aflu cu ce probabilitate modelul consideră că o imagine aparține unei anumite clase.

## Obiective

- Să înțeleg și să implementez algoritmul Eigenfaces.
- Să reprezint imaginile prin cât mai puține numere, păstrând principalele lor caracteristici.
- Să compar mai multe metode de clasificare: KNN, KNN ponderat și regresie logistică.
- Să verific cât de bune sunt probabilitățile oferite de modele.
- Să adaptez algoritmii la particularitățile imaginilor medicale.

**Partea matematică este implementată în Python, nu prin apelarea unor algoritmi de machine learning deja construiți.** Am folosit NumPy pentru calculele cu vectori și matrice, inclusiv pentru determinarea valorilor și vectorilor proprii. Scikit-learn a fost folosit în prima fază doar pentru încărcarea și împărțirea datelor.

## Faza I — Cum funcționează Eigenfaces

### 1. Analiza componentelor principale (PCA)

O imagine de 64 × 64 pixeli poate fi descrisă prin 4.096 de numere. PCA ne permite să o descriem prin mult mai puține, fără să pierdem prea mult din variația imaginilor.

Mai întâi, transformăm fiecare imagine într-un vector coloană $x_i \in \mathbb{R}^m$, unde $m$ este numărul pixelilor. Din cele $n$ imagini calculăm imaginea medie $\mu$, apoi o scădem din fiecare imagine pentru a vedea prin ce diferă acestea față de medie:

$$
\mu=\frac{1}{n}\sum_{i=1}^{n} x_i,\qquad
B=[x_1-\mu\;\;\cdots\;\;x_n-\mu].
$$

Calculăm apoi matricea de covarianță, care ne arată ce pixeli tind să varieze împreună:

$$
C=\frac{BB^T}{n-1}.
$$

Din matricea de covarianță obținem:

- **Vectorii proprii:** ne arată principalele tipare prin care imaginile diferă.
- **Valorile proprii:** ne arată cât de mult variază imaginile conform fiecărui tipar.

Vectorii proprii pot fi reprezentați și sub formă de imagini, numite Eigenfaces.

Calculul direct al vectorilor proprii poate fi dificil pentru imagini mari. Dacă avem mult mai mulți pixeli decât imagini, folosim o matrice mai mică, numită **matricea Gram**. În loc să lucrăm cu o matrice de dimensiune $m\times m$, lucrăm cu una de dimensiune $n\times n$ și reconstruim vectorii proprii:

$$
L=\frac{B^TB}{n-1},\qquad
Lu_i=\lambda_i u_i
\quad\Longrightarrow\quad
v_i=\frac{Bu_i}{\lVert Bu_i\rVert_2},\quad \lambda_i>0.
$$

Păstrăm doar cei $k$ vectori proprii care explică cea mai multă variație și îi așezăm în matricea $W$. Proiectăm fiecare imagine în noua bază:

$$
z=W^T(x-\mu).
$$

Pentru a vedea cât din variația inițială am păstrat, calculăm:

$$
r_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{i=1}^{m}\lambda_i}.
$$

De exemplu, putem compara imaginile folosind doar 40 de coordonate, în loc de 4.096. Această reprezentare mai simplă va fi folosită de algoritmii de clasificare.

### 2. Clasificarea probabilistică

După PCA, vrem să aflăm cărei clase îi aparține o imagine nouă. Am implementat trei metode.

**K-Nearest Neighbors (KNN)** caută cele mai asemănătoare $q$ imagini cunoscute, folosind distanța euclidiană. Dacă trei dintre cei cinci vecini aparțin unei clase, modelul îi atribuie acelei clase o probabilitate estimată de 60%.

**KNN ponderat** pornește de la aceeași idee, dar acordă mai multă importanță vecinilor aflați la distanțe mai mici. Ponderile și probabilitatea clasei $c$ se calculează astfel:

$$
w_i=\frac{1}{(d_i+\varepsilon)^\alpha},\qquad
\hat p_c=\frac{\sum_{i=1}^{q}w_i\,\mathbf{1}_{\{y_i=c\}}}{\sum_{i=1}^{q}w_i}.
$$

Cu cât $\alpha$ este mai mare, cu atât contează mai mult vecinii apropiați. Pentru $\alpha=0$, toți vecinii au aceeași pondere și revenim la KNN simplu.

**Regresia logistică** învață câtă importanță să acorde fiecărei coordonate obținute prin PCA. Ea calculează un scor pentru fiecare clasă, iar funcția Softmax transformă scorurile în probabilități între 0 și 1, cu suma egală cu 1:

$$
s_c=\theta_c^Tz+b_c,\qquad
p_c=\frac{e^{s_c}}{\sum_j e^{s_j}}.
$$

Pentru a învăța coeficienții, folosim **Gradient Descent**. Pornim de la coeficienți inițiali și îi ajustăm pas cu pas, astfel încât modelul să facă predicții mai bune. Funcția Cross-Entropy măsoară pierderea pe care vrem să o reducem:

$$
J=-\frac{1}{n}\sum_{i=1}^{n}\ln p_{i,y_i},\qquad
\Theta\leftarrow\Theta-\eta\nabla_{\Theta}J.
$$

### 3. Calibrarea probabilităților

Un model poate clasifica bine imaginile, dar poate fi prea sigur sau prea nesigur de răspunsurile sale. Dacă oferă în mod repetat o încredere de 80%, ne dorim să aibă dreptate în aproximativ 80% dintre acele cazuri.

Pentru aceasta folosim **Temperature Scaling**: împărțim scorurile regresiei logistice la o temperatură $T$ înainte de Softmax. Astfel, schimbăm probabilitățile fără să schimbăm clasa prezisă:

$$
p_c(T)=\frac{e^{s_c/T}}{\sum_j e^{s_j/T}},\qquad T>0.
$$

Dacă $T>1$, modelul devine mai puțin sigur, iar dacă $0<T<1$, devine mai sigur. Alegem temperatura care oferă cel mai mic Log Loss pe un set separat de calibrare.

Cum verificăm dacă probabilitățile s-au îmbunătățit? Folosim trei indicatori (cu cât sunt mai mici, cu atât mai bine):

- **Log Loss:** penalizează puternic modelul atunci când greșește și este foarte sigur de răspunsul greșit.
- **Brier Score:** calculează cât de mult diferă probabilitățile de rezultatele reale, $BS=\frac{1}{n}\sum_i\sum_c(p_{ic}-y_{ic})^2$.
- **ECE:** compară încrederea modelului cu proporția predicțiilor corecte, $ECE=\sum_j\frac{n_j}{n}|acc_j-conf_j|$.

### 4. Rezultate pe Olivetti Faces

Am testat mai întâi algoritmul pe Olivetti Faces: 400 de fotografii de 64 × 64 pixeli, cu 40 de persoane. Am urmărit câte imagini sunt recunoscute corect și cât de mult putem simplifica reprezentarea lor.

| Experiment | Rezultat |
|---|---:|
| Eigenfaces, 60 componente (testare 80 imagini) | 92,50% acuratețe |
| Eigenfaces, 40 componente (validare 80 imagini) | 93,75% acuratețe |
| Variație păstrată pentru 40 componente | 86,40% |
| Reducerea dimensionalității (4.096 → 40) | 99,02% |
| KNN ponderat optimizat ($q=5$, $\alpha=3$) | 93,75% acuratețe pe validare |
| Regresie logistică optimizată ($\eta=0,05$, 1.500 iterații) | 91,25% acuratețe pe validare |

Într-un experiment separat, cu o nouă împărțire a datelor, am calibrat regresia logistică. Temperatura aleasă a fost $T=0,4786$.

| Indicator | Înainte | După calibrare |
|---|---:|---:|
| Acuratețe | 96,25% | 96,25% |
| Log Loss | 0,2521 | 0,1071 |
| Brier Score (multiclasa) | 0,0866 | 0,0578 |
| ECE | 0,1371 | 0,0379 |

Am observat că 40 de componente au fost suficiente pentru a obține cea mai bună acuratețe pe validare dintre valorile testate, iar calibrarea a îmbunătățit probabilitățile fără să schimbe acuratețea. Experimentele au folosit împărțiri diferite ale datelor, așa că rezultatele nu pot fi comparate direct.

## Faza II — Clasificarea imaginilor ecografice mamare

În a doua parte am folosit aceiași algoritmi pe **BreastMNIST**, o bază de date cu 780 de imagini ecografice mamare, de 64 × 64 pixeli, în tonuri de gri.

De data aceasta nu mai recunoaștem persoane, ci avem două clase:

- **0:** normal sau benign;
- **1:** malign.

Prima problemă observată a fost că modelele identificau prea puține imagini maligne. În plus, KNN oferea uneori probabilități extreme, de 0% și 100%. Am adaptat algoritmii astfel:

| Tehnică | De ce am folosit-o |
|---|---|
| Regresie logistică ponderată | Avem mai puține imagini maligne, așa că le acordăm mai multă importanță în timpul antrenării: $w_1=(n_0/n_1)^\gamma$, cu $w_0=1$. |
| Regularizare L2 | Încercăm să evităm supraînvățarea prin penalizarea coeficienților foarte mari, adăugând $\frac{\lambda}{2}\lVert\Theta\rVert_F^2$ la pierdere. |
| Rată de învățare calculată matematic | În loc să alegem experimental cât de mare este fiecare pas Gradient Descent, îl calculăm folosind valoarea proprie maximă a matricei Gram ponderate și extinse. |
| Corecția termenului liber | Încercăm să compensăm schimbarea probabilităților produsă de ponderarea claselor: $b_1\leftarrow b_1-\ln(w_1)$. |
| Netezirea probabilităților KNN | Evităm probabilitățile de 0% și 100% folosind și proporția imaginilor maligne din setul de antrenament ($\pi$). |
| Grid Search propriu | Testăm 135 de combinații de parametri și alegem modelele cu cel mai bun ROC-AUC, apoi cu cel mai mic Log Loss în caz de egalitate. |
| Optimizarea pragului de clasificare | Testăm și alte praguri în loc de 50%, pentru a găsi un echilibru mai bun între identificarea imaginilor maligne și a celor non-maligne. |

În regresia logistică, noua funcție de pierdere ține cont atât de importanța fiecărei imagini, cât și de penalizarea coeficienților mari:

$$
J=-\frac{\sum_i w_{y_i}\ln p_{i,y_i}}{\sum_i w_{y_i}}
+\frac{\lambda}{2}\lVert\Theta\rVert_F^2.
$$

Pentru a alege mărimea pașilor Gradient Descent, folosim formula $\eta=1/(0,5\lambda_{\max}(G)+\lambda)$, unde $G$ este matricea Gram ponderată, construită din coordonatele PCA și o coloană de 1 pentru termenul liber.

În KNN, combinăm rezultatul vecinilor cu proporția imaginilor maligne din antrenament. Parametrul $\beta$ stabilește cât de mult contează această proporție:

$$
p_{final}=\frac{q\,p_{KNN}+\beta\pi}{q+\beta}.
$$

Dacă probabilitatea estimată de malignitate depășește sau este egală cu pragul $\tau$, modelul clasifică imaginea drept malignă ($\hat y=1$). Un prag mai mic poate ajuta la identificarea mai multor imagini maligne, dar poate duce și la clasificarea greșită a mai multor imagini benigne.

Alegem pragul pe baza **Balanced Accuracy**, media dintre sensibilitate (proporția imaginilor maligne identificate corect) și specificitate (proporția imaginilor non-maligne identificate corect). Astfel, ambele clase contează la fel:

$$
\mathrm{Balanced\ Accuracy}=\frac{\mathrm{Sensibilitate}+\mathrm{Specificitate}}{2}.
$$

### Ce parametri am ales pe setul de validare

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

Am comparat modelele pe 156 de imagini din setul oficial de testare, dintre care 42 maligne. Pe lângă acuratețe, sensibilitate și specificitate, am urmărit ROC-AUC (cât de bine separă modelul clasele) și indicatorii de evaluare a probabilităților.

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

**Ce am obținut?** La pragul 0,17, KNN optimizat a identificat 35 dintre cele 42 de imagini maligne. Numărul imaginilor maligne clasificate greșit a scăzut de la 26 (regresia logistică inițială calibrată) la 7. În schimb, numărul imaginilor benigne sau normale clasificate greșit a crescut de la 8 la 43.

Acest rezultat arată de ce nu ne putem baza doar pe acuratețe. Alegerea pragului depinde de echilibrul pe care vrem să îl obținem între cele două tipuri de erori. Schimbarea pragului modifică doar decizia de clasificare, nu probabilitățile calculate; de aceea ROC-AUC, Log Loss, Brier Score și ECE (calculat din clasa cu probabilitate maximă) sunt identice pentru cele două praguri KNN.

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
python -m pip install -r requirements.txt
```

Creează folderul `data/`. Descarcă [BreastMNIST 64 × 64](https://zenodo.org/records/10519652/files/breastmnist_64.npz?download=1) și salvează fișierul în `data/breastmnist_64.npz`.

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

Prin acest proiect am urmărit să înțeleg ce se află în spatele algoritmilor de clasificare, nu doar să folosesc modele deja construite. Am aplicat concepte din algebra liniară, statistică și probabilități, mai întâi pe fețe și apoi pe imagini ecografice mamare.

Am observat că mai multe componente PCA nu înseamnă neapărat rezultate mai bune și că un model cu o acuratețe bună poate rata multe imagini maligne. De aceea am analizat și sensibilitatea, specificitatea și calitatea probabilităților oferite.

Proiectul este unul academic. Am folosit același set BreastMNIST de testare în mai multe experimente și nu am verificat independent dacă imaginile aceluiași pacient apar în seturi diferite. Ar fi necesare teste pe alte date pentru a afla cât de bine funcționează modelul în situații noi. **Modelul nu este validat pentru diagnostic medical.**

## Referințe

- Turk, M., & Pentland, A. (1991). [Eigenfaces for Recognition](https://www.media.mit.edu/publications/eigenfaces-for-recognition-2/). *Journal of Cognitive Neuroscience*, 3(1), 71–86.
- [Olivetti Faces — Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html)
- [MedMNIST / BreastMNIST](https://medmnist.com/) — baza de date utilizată pentru demonstrația medicală.
