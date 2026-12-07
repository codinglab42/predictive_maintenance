# Ripresa: manutenzione predittiva

## Stato corrente — 7 dicembre 2026

La pipeline principale usa il dataset NASA IMS Bearing; FEMTO/PRONOSTIA resta
disponibile come percorso secondario. Il progetto e i modelli sono
sperimentali: i dati sono prove accelerate di laboratorio e non validano
allarmi o sostituzioni in un impianto reale.

### Pipeline IMS

- Archivio: `/mnt/shared/predictive-maintenance/downloads/ims_bearings.zip`.
  L'estrattore `scripts/extract_ims.py` usa per default
  `/mnt/shared/predictive-maintenance/raw/ims`; i dati grezzi e le cache sono
  esclusi da Git. Cache e risultati elaborati sono in
  `/mnt/shared/predictive-maintenance/processed`.
- Training: `python scripts/train_predictive_maintenance.py`. Per riusare le
  feature già estratte:
  `python scripts/train_predictive_maintenance.py --reuse-features`.
  L'implementazione IMS è in `scripts/train_ims_model.py`; i modelli e il
  metadata di preprocessing vengono salvati in `models/`.
- Il training usa `1st_test` e `3rd_test`; `2nd_test` è usato per valutazione
  esplorativa. Le sei feature per acquisizione sono RMS, deviazione standard,
  curtosi, asimmetria, picco-picco e fattore di cresta. Ogni bearing viene
  centrato sulla media dei primi 30 campioni; lo scaler è fit solo sul
  training. Nel `1st_test` le feature dei due canali sono calcolate
  separatamente e poi mediate.
- I target sono proxy: i bearing sani hanno target 0; per quelli che terminano
  in guasto, il 75% iniziale è 0 e l'ultimo 25% è 1.
- La pipeline confronta cinque modelli C++ via pybind11: regressione
  logistica, `DecisionTreeClassifier`, `RandomForestClassifier`, MLP `6-12-1`
  e GRU. L'albero usa `max_depth=6`, `min_samples_leaf=5`; la foresta usa 64
  alberi, profondità 12, foglia minima 5, seed 42, `n_jobs=1` e OOB attivo.
  Per entrambi gli alberi la probabilità positiva viene individuata tramite
  `classes_`. La GRU usa finestre di 15 acquisizioni per bearing.
- Per il confronto si usano istanti allineati del `2nd_test`; la soglia è
  scelta per ciascun modello dopo media mobile causale di 5 acquisizioni e
  conferma di 3 consecutive. Il replay web consente di selezionare il modello
  e regolarne la soglia, ma usa predizioni precalcolate: non esegue inferenza
  live.

### Integrazione e verifiche

- La libreria sorella `machineLearning` è alla versione 4.4.0 e include
  `RandomForestClassifier` con training parallelo e stime OOB. Il loader cerca
  prima `machineLearning/build-dev/` e poi `build/`, per preferire la build
  locale aggiornata. Usare Python 3.11: i binding compilati per CPython 3.11
  non sono caricabili dall'ambiente Python 3.12 del progetto.
- I modelli IMS e le metriche attualmente salvati non sono ancora stati
  rigenerati con la Random Forest. Non sovrascrivere artefatti esistenti senza
  verificare prima i percorsi effettivi di output.
- `python3.11 -m unittest discover -s tests -v` ha superato **66 test**. Smoke
  test della build `build-dev` superato per fit RF, training parallelo, OOB e
  serializzazione.
- È stato eseguito un retraining end-to-end temporaneo su cache IMS, salvando
  output e modelli in `/tmp` senza toccare gli artefatti del progetto. Tutti e
  cinque i modelli, il CSV delle predizioni, il modello RF e le diagnostiche
  OOB sono stati verificati. In questo run esplorativo la RF ha F1 0,7577,
  fit 21,876 s e inferenza 0,037 s; la GRU ha F1 0,7723. Le soglie sono state
  scelte sul `2nd_test`, quindi questi numeri non sono risultati indipendenti.
- Sulle cache IMS locali, un confronto del classificatore con i parametri
  correnti ha prodotto probabilità identiche con la vecchia e la nuova build
  per tutti i 3.936 campioni di test. Non è un retraining completo dei cinque
  modelli né una valutazione indipendente.

**Gli artefatti canonici in `models/` e `data/processed/` non sono stati
rigenerati.** La prova end-to-end temporanea dimostra che la pipeline a cinque
modelli funziona, ma la demo continua a usare i file già presenti finché non si
esegue il training con i percorsi di output concordati.

Le cache IMS sono presenti in `data/processed/`. Al momento della verifica
`/mnt/shared/predictive-maintenance` non era disponibile: verificare mount e
percorsi prima di usare i valori predefiniti. Esistono modifiche locali non
committate, incluse quelle dell'integrazione dell'albero: preservarle.

## Prossimi passi suggeriti

1. Usare un ambiente Python 3.11 compatibile e verificare il percorso del modulo
   caricato; evitare build precedenti a `ml_core` 4.4.0.
2. Concordare percorsi dei dati e degli output: il training salva cinque modelli
   e metadata in `models/` e può sovrascrivere artefatti esistenti. Usare
   `--model-dir` e `--processed-dir` espliciti durante la prima rigenerazione;
   controllare modelli, checksum, predizioni, copertura OOB e metriche.
3. Rivedere la selezione di soglie e modello predefinito: usare il `2nd_test`
   solo come analisi esplorativa; una scelta operativa richiede validazione
   separata per bearing/tempo e soglie definite senza leakage.
4. Rieseguire i test e verificare che la demo carichi i nuovi artefatti. Solo
   dopo aggiornare eventuali numeri nel README e nella presentazione, indicando
   che i risultati sono esplorativi.
5. Valutare opzionalmente pruning, pesi delle classi e strumenti di spiegazione
   dell'albero, selezionando i parametri su dati di validazione separati dal
   test. Un eventuale regressore richiede prima un target continuo appropriato
   e una valutazione dedicata.

## Limiti da mantenere espliciti

Le soglie e le metriche sono selezionate usando le etichette del `2nd_test`;
non sono una stima indipendente della generalizzazione. I punteggi non sono
calibrati e il benchmark non stabilisce una soglia operativa. L'avviso deve
indicare al massimo una verifica umana, mai prescrivere una sostituzione
automatica. Per una valutazione operativa servono requisiti concordati di
preavviso e costo, dati rappresentativi dell'impianto, validazione indipendente
e una fase controllata in shadow mode.

Gli esperimenti FEMTO, C-MAPSS e XJTU-SY restano benchmark distinti: non
aggregare le loro metriche con quelle IMS né interpretarli come prove di
prestazione industriale.
