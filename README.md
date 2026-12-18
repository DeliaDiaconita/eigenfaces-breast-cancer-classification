# Eigenfaces — Breast Cancer Classification

Proiect de matematică aplicată care extinde principiile algoritmului Eigenfaces la clasificarea imaginilor ecografice mamare. Soluția combină reducerea dimensionalității prin PCA cu două abordări de clasificare: KNN și regresie logistică.

Proiectul este organizat în două faze: implementarea și testarea algoritmilor pe Olivetti Faces, urmate de adaptarea lor la problema de clasificare binară din BreastMNIST (malign vs. normal/benign).

**PCA, clasificatorii, optimizarea hiperparametrilor, calibrarea și indicatorii de evaluare sunt implementați în Python.** NumPy este folosit pentru operațiile matriciale și descompunerea spectrală; Scikit-learn este utilizat în prima fază pentru încărcarea și împărțirea datelor, nu pentru antrenarea modelelor.

## Faza I — Eigenfaces și clasificarea probabilistică

### 1. PCA și optimizarea prin matricea Gram

Am ales PCA deoarece imaginile au un număr mare de caracteristici (pixeli), iar variațiile acestora sunt adesea corelate. Proiecția într-un subspațiu de dimensiune mai mică reduce costul clasificării și permite compararea imaginilor pe baza principalelor tipare de variație.

Pentru $n$ imagini reprezentate prin vectori $x_i\in\mathbb R^m$, calculăm media și matricea centrată:

$$
\mu=\frac{1}{n}\sum_{i=1}^{n} x_i,\qquad
B=[x_1-\mu\;\;\cdots\;\;x_n-\mu].
$$

Matricea de covarianță este

$$
C=\frac{BB^T}{n-1}.
$$

Vectorii proprii ai lui $C$ definesc direcțiile principale de variație ale datelor, iar valorile proprii indică dispersia pe fiecare direcție. În Eigenfaces, acești vectori pot fi reprezentați sub formă de imagini.

**Optimizarea calculului spectral.** Pentru fotografii de 64 × 64 pixeli, matricea $C$ are dimensiunea 4.096 × 4.096. Într-un experiment cu 320 de imagini de antrenament, matricea Gram are dimensiunea 320 × 320, adică aproximativ de 164 de ori mai puține elemente decât $C$.

Folosim faptul că $BB^T$ și $B^TB$ au aceleași valori proprii nenule. Calculăm mai întâi descompunerea spectrală a matricei mai mici:

$$
L=\frac{B^TB}{n-1},\qquad Lu_i=\lambda_i u_i.
$$

Înmulțind relația cu $B$ la stânga rezultă $C(Bu_i)=\lambda_i(Bu_i)$. Pentru $\lambda_i>0$, reconstruim vectorii proprii normalizați ai matricei de covarianță:

$$
v_i=\frac{Bu_i}{\lVert Bu_i\rVert_2}.
$$

Astfel, evităm descompunerea spectrală directă a matricei mari, fără să schimbăm subspațiul PCA obținut pentru componentele nenule.

**Alegerea dimensionalității.** Selectăm vectorii proprii corespunzători celor mai mari $k$ valori proprii și construim baza ortonormată $W$. Reprezentarea unei imagini în această bază este:

$$
z=W^T(x-\mu).
$$

Proporția variației păstrate se calculează prin

$$
r_k=\frac{\sum_{i=1}^{k}\lambda_i}{\sum_{i=1}^{m}\lambda_i}.
$$

Numărul de componente nu este ales exclusiv după variația păstrată. PCA nu folosește etichetele claselor, deci o componentă cu variație mare nu este neapărat utilă pentru clasificare. Am testat mai multe valori ale lui $k$ pe setul de validare și am preferat dimensiunea mai mică în caz de egalitate a acurateței.

### 2. KNN și KNN ponderat

KNN este o alegere naturală după PCA, deoarece clasificarea se poate face direct prin distanțe euclidiene între vectorii proiectați. Modelul nu trebuie să învețe coeficienți suplimentari; probabilitatea estimată pentru o clasă este proporția vecinilor care îi aparțin.

Am introdus și varianta ponderată, deoarece vecinii mai îndepărtați nu au neapărat aceeași relevanță ca cei apropiați. Pentru o imagine nouă, ponderile celor $q$ vecini sunt:

$$
w_i=\frac{1}{(d_i+\varepsilon)^\alpha},\qquad
\hat p_c=\frac{\sum_{i=1}^{q}w_i\,\mathbf{1}_{\{y_i=c\}}}{\sum_{i=1}^{q}w_i}.
$$

Exponentul $\alpha$ controlează cât de puternic sunt favorizați vecinii apropiați, iar $\varepsilon$ evită împărțirea la zero. Pentru $\alpha=0$, obținem KNN simplu.

Am optimizat simultan $q$ și $\alpha$ pentru a evita atât dependența de o singură imagine, cât și influența prea mare a vecinilor îndepărtați. Pe Olivetti Faces, trecerea de la KNN simplu cu cinci vecini la varianta ponderată optimizată a crescut acuratețea pe validare de la 80% la 93,75%.

### 3. Regresia logistică și Gradient Descent

Am folosit regresia logistică drept alternativă la KNN pentru a compara o metodă locală, bazată pe distanțe, cu un model care învață o regulă de clasificare din întregul set de antrenament.

În spațiul PCA, regresia logistică asociază fiecărei clase un scor liniar și folosește Softmax pentru clasificarea multiclasă:

$$
s_c=\theta_c^Tz+b_c,\qquad
p_c=\frac{e^{s_c}}{\sum_j e^{s_j}}.
$$

Coeficienții sunt determinați prin minimizarea funcției Cross-Entropy, folosind Gradient Descent:

$$
J=-\frac{1}{n}\sum_{i=1}^{n}\ln p_{i,y_i},\qquad
\Theta\leftarrow\Theta-\eta\nabla_\Theta J.
$$

Pentru $Z$ (matricea proiecțiilor imaginilor pe coloane), matricea caracteristicilor $X=Z^T$, matricea probabilităților $P$ și etichetele one-hot $Y$, gradientul coeficienților este $\nabla_\Theta J=X^T(P-Y)/n$. Această formulare permite actualizarea simultană a coeficienților prin operații matriciale.

Rata de învățare $\eta$ și numărul de iterații au fost selectate experimental. Am urmărit atât acuratețea, cât și scăderea funcției de pierdere: un model care reduce Cross-Entropy pe antrenament nu obține automat o acuratețe mai bună pe validare.

### 4. Calibrarea probabilităților

Deoarece proiectul urmărește estimarea probabilităților, nu doar predicția clasei, am calibrat regresia logistică prin Temperature Scaling. Metoda ajustează scorurile fără a schimba ordinea claselor, deci nu modifică predicția de tip argmax.

$$
p_c(T)=\frac{e^{s_c/T}}{\sum_j e^{s_j/T}},\qquad T>0.
$$

Temperatura $T$ este selectată prin minimizarea Log Loss pe un set separat de calibrare. Pentru $T>1$, distribuția probabilităților devine mai uniformă; pentru $T<1$, predicțiile devin mai concentrate în jurul claselor cu scoruri mari.

Am folosit trei indicatori complementari:

- **Log Loss** — penalizează puternic predicțiile greșite făcute cu încredere ridicată.
- **Brier Score** — eroarea pătratică a probabilităților față de etichetele reale: $BS=\frac{1}{n}\sum_i\sum_c(p_{ic}-y_{ic})^2$.
- **ECE (Expected Calibration Error)** — diferența medie ponderată dintre încrederea modelului și acuratețea observată pe intervale de încredere: $ECE=\sum_j\frac{n_j}{n}|acc_j-conf_j|$.

Log Loss și Brier Score evaluează calitatea predicțiilor probabilistice, în timp ce ECE urmărește calibrarea încrederii asociate predicției.

### 5. Rezultate pe Olivetti Faces

Setul conține 400 de imagini de 64 × 64 pixeli, aparținând unui număr de 40 de persoane. În experimentul de selecție a componentelor și hiperparametrilor, datele au fost împărțite în antrenament (60%), validare (20%) și testare (20%).

| Experiment | Rezultat |
|---|---:|
| Eigenfaces, 60 componente (testare 80 imagini) | 92,50% acuratețe |
| Eigenfaces, 40 componente (validare 80 imagini) | 93,75% acuratețe |
| Variație păstrată pentru 40 componente | 86,40% |
| Reducerea dimensionalității (4.096 → 40) | 99,02% |
| KNN ponderat optimizat ($q=5$, $\alpha=3$) | 93,75% acuratețe pe validare |
| Regresie logistică optimizată ($\eta=0,05$, 1.500 iterații) | 91,25% acuratețe pe validare |

Rezultatele pentru $k=40$ și $k=200$ au avut aceeași acuratețe pe validare (93,75%), deși variația păstrată a crescut de la 86,40% la 99,53%. Am ales 40 de componente, deoarece informația suplimentară nu a îmbunătățit clasificarea în acest experiment.

În experimentul separat de calibrare, temperatura optimă a fost $T=0,4786$.

| Indicator | Înainte | După calibrare |
|---|---:|---:|
| Acuratețe | 96,25% | 96,25% |
| Log Loss | 0,2521 | 0,1071 |
| Brier Score (multiclasa) | 0,0866 | 0,0578 |
| ECE | 0,1371 | 0,0379 |

Calibrarea a redus toți cei trei indicatori de eroare probabilistică, păstrând acuratețea. Valorile din experimentele cu împărțiri diferite ale datelor nu constituie o comparație directă între modele.

## Faza II — Adaptarea la clasificarea ecografiilor mamare

Am reutilizat PCA și clasificatorii pe BreastMNIST: 780 de imagini în tonuri de gri, de 64 × 64 pixeli, cu două clase (0 — normal/benign, 1 — malign).

În această etapă au apărut două probleme: clasele sunt dezechilibrate, iar probabilitățile KNN pot fi extreme. În comparație cu recunoașterea facială, acuratețea globală este mai puțin informativă, deoarece un model poate obține rezultate aparent bune favorizând clasa majoritară.

### 1. Regresie logistică ponderată

Pentru a crește contribuția clasei maligne în timpul antrenării, am introdus ponderarea claselor:

$$
w_0=1,\qquad w_1=\left(\frac{n_0}{n_1}\right)^\gamma.
$$

Exponentul $\gamma$ controlează intensitatea ponderării. Valoarea 0 păstrează ponderi egale, iar valoarea 1 compensează raportul dintre numărul de observații din cele două clase.

Am introdus și regularizarea L2, pentru a testa dacă penalizarea coeficienților mari îmbunătățește generalizarea. Noua funcție de pierdere este

$$
J=-\frac{\sum_i w_{y_i}\ln p_{i,y_i}}{\sum_i w_{y_i}}
+\frac{\lambda}{2}\lVert\Theta\rVert_F^2.
$$

Gradientul include atât contribuția ponderată a observațiilor, cât și termenul suplimentar $\lambda\Theta$. Regularizarea se aplică doar coeficienților, nu termenilor liberi.

**Rata de învățare.** În loc să păstrez valoarea determinată pe fotografiile faciale, am calculat pasul Gradient Descent folosind o limită superioară a curburii funcției de pierdere:

$$
\eta=\frac{1}{0.5\,\lambda_{\max}(G)+\lambda}.
$$

Aici $G$ este matricea Gram ponderată a caracteristicilor PCA, extinse cu termenul liber. Valoarea proprie maximă oferă o limită asupra curburii și permite alegerea unui pas adaptat datelor.

**Corecția probabilităților.** Ponderarea schimbă distribuția efectivă a claselor în funcția de pierdere. Pentru a compensa acest efect, am ajustat diferența dintre scorurile claselor prin corecția $b_1\leftarrow b_1-\ln(w_1)$, înainte de Temperature Scaling. Corecția nu garantează singură calibrarea, de aceea am păstrat un set separat pentru alegerea temperaturii.

### 2. KNN ponderat cu netezirea probabilităților

KNN poate atribui probabilitatea zero clasei reale dacă aceasta nu apare printre vecinii selectați. Acest comportament explică valorile mari de Log Loss obținute inițial pe BreastMNIST. În plus față de optimizarea distanțelor și a numărului de vecini, am introdus netezirea probabilităților folosind proporția clasei maligne din setul de antrenament:

$$
p_{final}=\frac{q\,p_{KNN}+\beta\pi}{q+\beta},
$$

unde $\pi$ este proporția clasei maligne, iar $\beta$ stabilește intensitatea netezirii.

Pentru $\beta>0$ și $0<\pi<1$, probabilitatea estimată nu mai poate ajunge exact la 0 sau 1. Metoda păstrează contribuția vecinilor, dar reduce caracterul extrem al estimărilor lor. În experiment, Log Loss pentru KNN ponderat a scăzut de la 2,2868 la 0,4680 după optimizarea hiperparametrilor și introducerea netezirii.

### 3. Optimizarea hiperparametrilor și a pragului de clasificare

Hiperparametrii identificați pe date faciale nu sunt neapărat potriviți imaginilor medicale. Am implementat un Grid Search care testează toate combinațiile din următoarele grile:

| Parametru | Valori testate |
|---|---|
| Componente PCA ($k$) | 20, 40, 80 |
| Ponderarea claselor ($\gamma$) | 0; 0,5; 1 |
| Regularizare L2 ($\lambda$) | 0; 0,01; 0,1 |
| Vecini KNN ($q$) | 3, 5, 9, 15 |
| Exponentul distanței ($\alpha$) | 0, 1, 3 |
| Netezirea probabilităților ($\beta$) | 0,5; 1; 2 |

Am evaluat 27 de configurații ale regresiei logistice și 108 configurații KNN. Pentru a reduce timpul de calcul, descompunerea spectrală este realizată o singură dată pe datele de antrenament, iar vecinii și distanțele sunt calculați o singură dată pentru fiecare dimensiune PCA testată.

Modelele sunt selectate după ROC-AUC, cu Log Loss drept criteriu secundar în caz de egalitate. ROC-AUC permite compararea capacității de a separa clasele fără a depinde de un prag fix. Pragul este optimizat ulterior pe setul de validare, maximizând Balanced Accuracy:

$$
\mathrm{Balanced\ Accuracy}=\frac{\mathrm{Sensibilitate}+\mathrm{Specificitate}}{2}.
$$

Acest criteriu acordă aceeași importanță celor două clase, indiferent de dimensiunea lor. În total, am testat 81 de praguri între 0,1 și 0,9.

Pentru păstrarea separării între etape, am extras un set de validare stratificat din datele oficiale de antrenament. Setul oficial de validare BreastMNIST a fost folosit pentru calibrarea temperaturii, iar evaluarea finală a fost făcută pe setul oficial de testare.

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

Rezultatele selecției indică 40 de componente pentru ambele modele. În cazul regresiei logistice, ponderarea integrală a claselor ($\gamma=1$) a fost preferată, însă regularizarea L2 nu a îmbunătățit criteriul de selecție în grila testată ($\lambda=0$).

### 4. Rezultate pe BreastMNIST

Evaluarea folosește 156 de imagini, dintre care 42 maligne.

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

KNN optimizat obține cel mai bun ROC-AUC (0,8260), Log Loss (0,4680), Brier Score și ECE dintre modelele comparate. La pragul standard de 0,5, acuratețea este 81,41%, dar sensibilitatea rămâne 42,86%.

La pragul optimizat de 0,17, sensibilitatea crește la **83,33%**: modelul identifică 35 din cele 42 de imagini maligne. Față de regresia logistică inițială calibrată, numărul de fals negative scade de la 26 la 7, însă fals pozitivele cresc de la 8 la 43. Balanced Accuracy ajunge la 72,81%.

Această comparație evidențiază efectul optimizării pragului: se modifică decizia finală, nu probabilitățile estimate. De aceea ROC-AUC, Log Loss, Brier Score și ECE (bazat pe clasa cu probabilitate maximă) rămân identice pentru cele două praguri ale KNN.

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

Principala contribuție a proiectului este integrarea metodelor de algebră liniară, statistică și optimizare într-un algoritm propriu de clasificare probabilistică. Experimentele evidențiază trei aspecte: PCA poate reduce considerabil dimensionalitatea fără să afecteze clasificarea în configurația testată; calitatea probabilităților nu este echivalentă cu acuratețea; alegerea pragului și ponderarea claselor au un rol important atunci când datele sunt dezechilibrate.

Rezultatele pe BreastMNIST rămân exploratorii. Setul de testare a fost utilizat în experimente succesive, iar separarea la nivel de pacient nu a fost verificată independent. Validarea pe date independente este necesară înainte de a trage concluzii despre generalizarea modelului. **Proiectul este academic, nu un instrument validat pentru diagnostic medical.**

## Referințe

- Turk, M., & Pentland, A. (1991). [Eigenfaces for Recognition](https://www.media.mit.edu/publications/eigenfaces-for-recognition-2/). *Journal of Cognitive Neuroscience*, 3(1), 71–86.
- [Olivetti Faces — Scikit-learn](https://scikit-learn.org/stable/modules/generated/sklearn.datasets.fetch_olivetti_faces.html)
- [MedMNIST / BreastMNIST](https://medmnist.com/) — baza de date utilizată pentru demonstrația medicală.
