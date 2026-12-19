# Massima verosimiglianza per reti neurali: autenticazione di banconote

Rete neurale scritta da zero in MATLAB e addestrata con il metodo della massima verosimiglianza, per riconoscere le banconote contraffatte. È il progetto del corso *Metodi matematici e statistici per le applicazioni II* della laurea magistrale in Matematica all'Università degli Studi di Catania (anno accademico 2025-2026).

La rete non usa toolbox di deep learning: la propagazione in avanti, le derivate esatte della log-verosimiglianza e il metodo del gradiente sono implementati a mano, con le formule ricavate nella relazione.

> **English summary.** A feed-forward neural network (4 → 10 → 6 → 1) written from scratch in MATLAB, without any deep learning toolbox. It is trained by maximum likelihood with exact gradients and plain gradient ascent to detect forged banknotes (UCI Banknote Authentication dataset). It classifies correctly all 274 test banknotes and 97.5% of a noisy test set. Code, comments and report are in Italian.

![Architettura della rete](figure/architettura_rete.png)

## Il metodo

Ogni banconota è descritta da un vettore $x \in \mathbb{R}^4$ e ha un'etichetta $y \in \{0, 1\}$ (0 = autentica, 1 = contraffatta). Il modello assume che, fissato $x$, la risposta sia una variabile di Bernoulli con parametro $q = f(x, \theta)$, dove $f$ è la rete neurale e $\theta$ sono i suoi 123 pesi e bias.

- **Log-verosimiglianza.** Per risposte indipendenti è $\log L_\theta = \sum_i \left[ y_i \log q_i + (1 - y_i) \log(1 - q_i) \right]$, cioè l'opposto dell'entropia incrociata binaria.
- **Architettura.** Due strati nascosti con 10 e 6 neuroni e attivazione $\tanh$; uscita con funzione logistica, che dà la probabilità che la banconota sia contraffatta.
- **Derivate esatte.** Il gradiente rispetto a pesi e bias si ottiene strato per strato con la regola della catena (retropropagazione), partendo da $\delta^{(3)}_i = y_i - q_i$.
- **Addestramento.** Metodo del gradiente in salita per 1500 epoche, con passo $\eta = 0{,}001$ e pesi iniziali casuali. Gli ingressi sono standardizzati con media e deviazione standard del solo insieme di addestramento.
- **Classificazione.** Una banconota è dichiarata contraffatta se $q \ge 0{,}5$.

La relazione mostra anche, in generale, che con la massima verosimiglianza un modello gaussiano porta ai minimi quadrati, uno di Bernoulli all'entropia incrociata binaria e uno categoriale all'entropia incrociata categoriale.

## Dati

Il dataset è il [Banknote Authentication](https://archive.ics.uci.edu/dataset/267/banknote+authentication) dell'UCI Machine Learning Repository (V. Lohweg, 2012). Contiene 1372 banconote, 762 autentiche e 610 contraffatte. Le quattro caratteristiche (varianza, asimmetria, curtosi ed entropia) sono ricavate dalla trasformata wavelet di immagini acquisite con una telecamera industriale.

![Dati del dataset](figure/dataset_banconote.png)

Il dataset è diviso in modo stratificato:

| Insieme | Osservazioni | Uso |
| --- | ---: | --- |
| Addestramento | 1098 (80%) | stima dei parametri |
| Test | 274 (20%) | verifica su dati mai visti |
| Test con rumore | 200 | 200 banconote del test con rumore gaussiano pari al 15% della deviazione standard di ogni caratteristica |

L'ultimo insieme è una prova di robustezza: simula un secondo lettore ottico, meno preciso.

## Risultati

Durante l'addestramento la log-verosimiglianza sale rapidamente verso zero:

| Epoca | Log-verosimiglianza | Accuratezza in addestramento |
| ---: | ---: | ---: |
| 1 | −816,65 | 46,54% |
| 25 | −42,03 | 98,63% |
| 100 | −15,91 | 99,73% |
| 300 | −2,52 | 100,00% |
| 750 | −0,64 | 100,00% |
| 1500 | −0,26 | 100,00% |

Sui dati di test, la rete addestrata ottiene:

| Insieme | Log-verosimiglianza | Accuratezza |
| --- | ---: | ---: |
| Test | −0,09 | 100,00% (274 su 274) |
| Test con rumore | −16,39 | 97,50% (195 su 200) |

Matrice di confusione sul test:

| | Predetta autentica | Predetta contraffatta |
| --- | ---: | ---: |
| **Autentica** | 152 | 0 |
| **Contraffatta** | 0 | 122 |

## Struttura del repository

```
addestramento_rete_MV.m              addestramento della rete con la massima verosimiglianza
applicazione_rete_nuovo_dataset.m    uso della rete addestrata sul test e sul test con rumore
data_banknote_authentication.txt     dataset (UCI, licenza CC BY 4.0)
relazione/                           relazione del progetto (PDF)
figure/                              figure di questo README
```

Nei commenti del codice, "tesina" indica la relazione in `relazione/`; le equazioni e le sezioni citate sono quelle del PDF.

## Requisiti

MATLAB R2019a o successivo, senza toolbox aggiuntivi.

## Come si usa

Apri MATLAB nella cartella del repository ed esegui gli script in quest'ordine:

1. `addestramento_rete_MV.m`: legge il dataset, lo divide, addestra la rete e mostra l'andamento di log-verosimiglianza e accuratezza. Salva la rete in `rete_addestrata_MV.mat` e l'insieme di test in `dataset_test_indipendente.mat`.
2. `applicazione_rete_nuovo_dataset.m`: carica la rete salvata, la applica al test e al test con rumore, stampa log-verosimiglianza, accuratezza e matrice di confusione e disegna gli istogrammi delle probabilità previste.

I semi casuali sono fissati (`rng(42)` per l'addestramento, `rng(100)` per il rumore), quindi ogni esecuzione dà gli stessi risultati. Se il file del dataset non è nella cartella corrente, il primo script lo scarica dall'UCI.

## Relazione

La relazione completa è in [`relazione/Massima_verosimiglianza_reti_neurali.pdf`](relazione/Massima_verosimiglianza_reti_neurali.pdf). Contiene:

- il metodo della massima verosimiglianza;
- la struttura delle reti neurali feed-forward e la loro parametrizzazione;
- la massima verosimiglianza applicata alle reti, per la regressione gaussiana e per la classificazione binaria e multiclasse;
- l'applicazione in MATLAB descritta qui.

## Riferimenti

- V. Romano, *Appunti del corso Metodi matematici e statistici per le applicazioni II*, Università di Catania.
- P. Mehta, M. Bukov, C.-H. Wang, A. G. R. Day, C. Richardson, C. K. Fisher, D. J. Schwab, *A high-bias, low-variance introduction to Machine Learning for physicists*, Physics Reports 810 (2019).
- V. Lohweg, *Banknote Authentication* (2012), UCI Machine Learning Repository, https://doi.org/10.24432/C55P57.

## Autore

Francesco Crimi, laurea magistrale in Matematica, Università degli Studi di Catania.

## Licenza

Il codice è distribuito con licenza MIT: vedi il file `LICENSE`. Il dataset è dell'UCI Machine Learning Repository ed è distribuito con licenza Creative Commons Attribution 4.0 (CC BY 4.0).
