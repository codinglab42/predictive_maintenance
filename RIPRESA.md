# Ripresa: manutenzione predittiva

## Stato corrente — 9 dicembre 2026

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

- La libreria sorella `machineLearning` è alla versione 4.5.0 e include `IsolationForest`,
  `RandomForestClassifier` con training parallelo e stime OOB. Il loader cerca
  prima `machineLearning/build-dev/` e poi `build/`, per preferire la build
  locale aggiornata. Usare Python 3.11: i binding compilati per CPython 3.11
  non sono caricabili dall'ambiente Python 3.12 del progetto.
- I modelli IMS e le metriche attualmente salvati non sono ancora stati
  rigenerati con la Random Forest. Non sovrascrivere artefatti esistenti senza
  verificare prima i percorsi effettivi di output.
- `python3.11 -m unittest discover -s tests` ha superato **110 test** (9 dicembre 2026, build 4.5.0). Smoke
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

Le cache IMS sono presenti in `data/processed/`; i dati grezzi in
`/mnt/shared/predictive-maintenance/raw/` (`care`, `cmapss`, `femto`, `hydraulic`, `ims`,
`metropt3`, `xjtu_sy`). Verificare mount e percorsi prima di usare i valori predefiniti.
I due repository erano puliti e allineati al remoto il 9 dicembre 2026.

## Prossimi passi suggeriti

0. Benchmark su dati reali: MetroPT-3, Hydraulic e CARE sono chiusi (sezione sotto).
   Idee aperte: modello delle condizioni operative per CARE (serve un set di conferma
   nuovo), causRCA (compatto, guasti simulati), presentazione da rigenerare (cita
   `ml_core` 4.4.0).
1. Usare un ambiente Python 3.11 compatibile e verificare il percorso del modulo
   caricato; evitare build precedenti a `ml_core` 4.4.0 (4.5.0 per `IsolationForest`).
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

## Benchmark e dataset (aggiornato il 9 dicembre 2026)

Protocollo: `docs/evaluation-protocol.md`; riepilogo versionato dei risultati:
`docs/predictive-maintenance-results.md`. Gli output completi (report JSON e
CSV per seed) sono in `data/processed/evaluation/`, ignorata da Git; usare
sempre nuove directory di output. I risultati C-MAPSS e IMS sono esplorativi
(test già osservati, seed non indipendenti); le etichette IMS sono proxy.

- **Anomalie sintetiche con Isolation Forest** (5 seed, medie test): asset
  osservati z-score recall 0,35 e 0,0068 falsi episodi per passo sano, IF 0,45
  e 0,0131; asset nuovi (2 eventi per seed) z-score 0,20/0,0081, IF 0,30/0,0243.
  Su asset osservati IF supera il budget 0,01 sul test in 3 seed su 5: non è
  un miglioramento dimostrato a parità di falsi allarmi.
- Su FD001 la Random Forest RUL sovrastima spesso nella fascia 1–30 cicli
  (errore medio firmato +12,33): diagnosi retrospettiva, non causale.
- **MetroPT-3** (scaricato in `/mnt/shared/predictive-maintenance/raw/metropt3/`,
  CC BY 4.0): `scripts/benchmark_metropt3_anomaly.py` (`--protocol 1|2`,
  protocollo sezioni 7 e 7.1, risultati in `docs/predictive-maintenance-results.md`).
  Protocollo 1: 4/4 eventi rilevati ma allarme attivo nel 17–33% del tempo sano,
  quindi non informativo. Protocollo 2 (stati operativi, budget sul tempo in
  allarme, cooldown 6 h; scritto dopo aver visto il test del primo): allarmi
  nel budget ma 0/2 eventi di test rilevati da z-score e IF: non informativo
  secondo la regola fissata (rapporto evento/sano ≥ 5). Non ritoccare i
  parametri sul test già visto. Idee non testate: feature per ciclo, finestre
  più lunghe, rifit periodico; richiederebbero un nuovo protocollo e meglio un
  dataset con etichette più precise (poi valutati: Hydraulic Systems, CARE).
  Protocollo 3 (sezione 7.2: finestre orarie con feature di ciclo, riferimento
  mobile di 56 giorni, `--protocol 3`) eseguito: non informativo (rapporto
  evento/sano < 1; 1 evento su 2 rilevato da IF in 4 seed su 5, vicino al caso).
  Conclusione: smettere di iterare su MetroPT-3 sullo stesso test; passare a
  Hydraulic Systems o CARE.
- **Hydraulic Systems** (protocollo sez. 8, eseguito senza tuning, risultati in
  `docs/predictive-maintenance-results.md`): cooler AUC ~0.995 ma soglia instabile
  (inconclusivo); accumulatore rilevato solo da IF (AUC 0.88); valvola e perdita
  pompa nessuna separazione. Output in `data/processed/evaluation/hydraulic-anomaly`.
- **Hydraulic protocollo 2** (soglia out-of-fold, sez. 8.1): soglia molto piu stabile
  ma raffreddatore ancora inconcludente solo sul seed 42 (un gruppo da 230 cicli,
  condizione normale atipica, domina il test); accumulatore IF ancora rilevato.
  Output in `data/processed/evaluation/hydraulic-anomaly-v2`.
- **Hydraulic protocollo 3** (gruppi bilanciati, sez. 8.2): raffreddatore IF rilevato
  (AUC 1.0, FA<=8%), accumulatore IF rilevato (0.90), perdita pompa IF rilevata (0.84,
  inatteso, ma richiamo 22% e test riusato per la terza volta), valvola nessuna
  separazione. Output in `data/processed/evaluation/hydraulic-anomaly-v3`.
- **Hydraulic conferma protocollo 3** (seed 101-110, sez. 8.3): confermati accumulatore IF
  rilevato (AUC 0.88, FA<=9%), valvola nessuna separazione; NON confermati raffreddatore IF
  (AUC 1.0 ma FA>10% in 2 seed su 10 -> inconcludente) e perdita pompa IF (AUC 0.83, >=0.8 in
  7 seed su 10 -> inconcludente). Hydraulic chiuso.
  Output in `data/processed/evaluation/hydraulic-anomaly-v3-confirm`.
- **CARE** v6 (protocollo sez. 9/9.1, un run senza tuning, `scripts/benchmark_care_anomaly.py`,
  dati in `/mnt/shared/predictive-maintenance/raw/care`, parchi A e B): farm B nessuna rilevazione (0/6 anomalie, 0/9 falsi allarmi,
  nessuna abilita); farm A la baseline status da sola prende 12/12 (AUC 1.0) e i detector
  non sono accreditati. Licenza CC BY-SA 4.0. Output in `data/processed/evaluation/care-anomaly`.
- **CARE protocollo 2** (sez. 9.2, soglia 0.95, un run, output `care-anomaly-v2`): farm C (58 dataset,
  conferma) z-score AUC 0.82, TPR 0.63, FPR 0.19 = prova positiva ma NON accreditata perche la baseline
  status fa AUC 0.91; forest AUC 0.80, inconcludente. Farm C ora usata. Prossimo: modello condizioni
  operative (protocollo 3) richiederebbe un nuovo set di conferma.
- Rilevare uno stato anomalo non equivale a prevedere un guasto futuro;
  verificare licenze e disponibilità prima di usare o ridistribuire dati.

## Dataset pubblici: valutazione e priorità (MetroPT-3, Hydraulic e CARE già valutati)

La lista originale è in `/mnt/shared/predictive-maintenance/datasets.txt`.
Il motore resta indipendente dai singoli dataset.

1. **Dati già disponibili**: sfruttare C-MAPSS, IMS, FEMTO/PRONOSTIA e
   XJTU-SY prima di aggiungere nuove pipeline. C-MAPSS è simulato; IMS usa
   etichette proxy, non onset di guasto verificati. FEMTO-ST ha realizzato
   PRONOSTIA: non è un dataset originario NASA. Nella challenge FEMTO i sei
   bearing di training sono run-to-failure, mentre gli undici di test sono
   troncati. Non usare test già osservati come conferma indipendente.
2. **[MetroPT-3](https://archive.ics.uci.edu/dataset/791/metropt%2B3%2Bdataset)**:
   dati operativi reali di un compressore ferroviario, utili per un successivo
   benchmark temporale di anomalie. I rapporti di manutenzione non sono
   etichette puntuali verificate: definire e documentare le finestre evento.
   La documentazione riporta frequenze discordanti: controllare i timestamp
   prima di calcolare metriche per unità di tempo.
3. **[Hydraulic Systems](https://archive.ics.uci.edu/dataset/447/condition%2Bmonitoring%2Bof%2Bhydraulic%2Bsystems)**:
   banco prova reale controllato con stati graduati di diversi componenti,
   utile per classificazione e anomaly detection. Le condizioni annotate
   non implicano necessariamente run-to-failure o onset noti; i risultati
   su un banco non dimostrano prestazioni su una flotta industriale.
4. **[AI4I 2020](https://archive.ics.uci.edu/dataset/601/ai4i%2B2020%2Bpredictive%2Bmaintenance%2Bdataset)**:
   sintetico e leggero, adatto a smoke test di classificazione, categoriche
   e sbilanciamento. Non usare gli indicatori delle modalità di guasto come
   feature per predire `Machine failure`: sarebbe leakage. Le modalità
   possono sovrapporsi e non vanno assunte mutuamente esclusive.
5. **[SCANIA Component X](https://researchdata.se/en/catalogue/dataset/2024-34/1)**:
   flotta reale con misure e riparazioni, interessante per split per veicolo
   ma più complessa. La versione consultata risulta deprecata: verificare
   versione corrente, disponibilità e presenza delle etichette di test prima
   di pianificare un benchmark confermativo.

Altri candidati: **Azure PdM** è sintetico e adatto a test end-to-end con
telemetria ed eventi, evitando join che introducano informazioni future;
**[APS Scania](https://archive.ics.uci.edu/dataset/421)** è reale e utile
per classificazione sbilanciata e costi asimmetrici, ma i negativi sono
camion con guasti non APS, non necessariamente sani, e non va presunta una
cronologia per asset. **[CWRU](https://engineering.case.edu/bearingdatacenter/download-data-file)**
contiene vibrazioni con difetti indotti: separare le acquisizioni prima di
creare finestre e non interpretarlo automaticamente come benchmark RUL.
**PHM Challenges** è una famiglia di competizioni, da valutare per anno.
**Pneuma** è molto grande: l'articolo lo descrive come pubblico, ma download
e licenza non sono ancora stati verificati.

### Ulteriori dataset individuati

- **[CARE - turbine eoliche](https://zenodo.org/records/15846963)**: dati
  SCADA reali di 36 turbine e tre parchi, con eventi associati a guasti.
  È il candidato più interessante tra quelli nuovi per anomalie e valutazioni
  per asset. Verificare versione e significato delle etichette; gli autori
  segnalano valori implausibili in alcune statistiche dei sensori. Definire
  split per tempo e per turbina senza sovrapporre episodi tra split.
- **[causRCA](https://zenodo.org/records/15876410)**: dataset compatto
  di un tornio industriale, utile per anomalie e diagnosi delle cause.
  I dati di funzionamento normale sono reali, ma i guasti etichettati sono
  simulati su un gemello digitale; non confondere differenze tra ambienti con
  capacità di rilevare guasti reali. I timestamp pubblicati non garantiscono
  l'ordine esatto dei cambiamenti tra variabili.
- **[Paderborn Bearing](https://mb.uni-paderborn.de/en/kat/research/bearing-datacenter/data-sets-and-download)**:
  vibrazioni e correnti di cuscinetti sani e danneggiati in diverse condizioni,
  utili per classificazione e robustezza. Sono prove di laboratorio, con danni
  artificiali e danni da vita accelerata; separare i cuscinetti e le
  acquisizioni tra split. La licenza è non commerciale.
- **[NASA Milling Wear](https://data.nasa.gov/dataset/milling-wear)**:
  esperimenti di fresatura con usura misurata dell'utensile, utili per
  regressione e monitoraggio del degrado. È un esperimento controllato;
  verificare struttura e disponibilità del download prima di preparare
  una pipeline.
- **[Backblaze Drive Stats](https://www.backblaze.com/cloud-storage/resources/hard-drive-test-data)**:
  misure giornaliere e guasti di una grande flotta reale di dischi, utili
  per storico, split per asset e sbilanciamento. Il dominio è informatico,
  i dati sono voluminosi e lo schema cambia nel tempo; verificare la
  definizione di guasto e le condizioni d'uso, che vietano la vendita dei
  dati stessi.
- **[MIMII DUE](https://zenodo.org/records/4740355)**: suoni normali e
  anomali di pompe, valvole e altre macchine, utili per anomalie e variazioni
  delle condizioni operative. Richiede elaborazione audio e usa una licenza
  non commerciale CC BY-NC-SA 4.0.
- **[SECOM](https://archive.ics.uci.edu/dataset/179/secom)**: dati reali di
  produzione con molte feature, valori mancanti e classi sbilanciate, utili
  per preprocessing e classificazione. L'etichetta riguarda la qualità del
  prodotto, non un guasto della macchina.

Per Isolation Forest il benchmark sintetico, MetroPT-3, Hydraulic Systems e CARE sono
stati eseguiti (risultati sopra); resta causRCA come esperimento compatto e
controllato. Rilevare uno stato anomalo non equivale a prevedere un guasto
futuro; verificare licenze e disponibilità prima di usare o ridistribuire dati.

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
