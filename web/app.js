"use strict";

const translations = {
  it: {
    language: "Lingua", scenario: "Scenario", historical: "Storico", simulated: "Simulato",
    maintenanceView: "Manutenzione", dataModelsView: "Dati e modelli",
    regressionTestHeading: "Valutazione finale",
    regressionRunSelect: "Esperimento di regressione",
    evaluateRegressionTest: "Valuta sul test (una sola volta)",
    confirmRegressionTest: "Confermi la valutazione finale sul test? Non sarà possibile riutilizzare questo test.",
    regressionTestConsumed: "Test finale già valutato",
    regressionTestPending: "test finale non valutato",
    activeArtifact: "Attivo",
    rollbackArtifact: "Ripristina artefatto precedente",
    confirmActivation: (scenario, task, targetType, previous, next, reason) =>
      `Confermi l'attivazione per ${scenario} (${task}/${targetType})?\n` +
      `Artefatto sostituito: ${previous}\nNuovo artefatto: ${next}\nMotivo: ${reason}`,
    confirmRollback: (scenario, task, targetType, active, reason) =>
      `Confermi il rollback per ${scenario} (${task}/${targetType})?\n` +
      `Artefatto sostituito: ${active}\nSarà ripristinato il precedente artefatto compatibile dalla cronologia.\nMotivo: ${reason}`,
    activeModelsHeading: "Modelli attivi nello scenario",
    activeModelsDescription: "Lo stato è riferito all'artefatto attivo per ogni task e tipo target.",
    noActiveModel: "Nessun modello attivo",
    artifactPrefix: "Artefatto",
    manifestDetails: "Dettagli tecnici",
    manifestVersion: "Versione manifest",
    modelVersion: "Versione motore",
    serializerVersion: "Formato serializzazione",
    features: "Feature",
    targetColumn: "Target",
    split: "Split",
    metrics: "Metriche",
    labelNature: "Provenienza / natura etichetta",
    limits: "Limiti dichiarati",
    horizonBins: "Fasce orizzonte RUL",
    horizonCoverage: "Copertura per fascia",
    validationMetrics: "Metriche validation",
    checksum: "SHA-256",
    targetUnit: "Unità target",
    horizon: "Orizzonte",
    rulCap: "Cap RUL",
    activeManifestUnavailable: "Manifest dell'artefatto attivo non disponibile.",
    activeArtifactError: (message) => `Impossibile caricare lo stato dei modelli: ${message}`,
    badgeRulIndependent: "RUL con test indipendente eseguito",
    badgeRulUnvalidated: "RUL non validata",
    badgeRulProvided: "RUL dichiarata, non verificata",
    badgeRulUnavailable: "RUL non disponibile o non verificata",
    badgeNumeric: "Stima numerica",
    badgeSynthetic: "Dati sintetici",
    badgeProxy: "Etichetta proxy",
    syntheticDisclaimer: "Non costituisce validazione industriale",
    batchHeading: "Inferenza batch",
    batchCsvFile: "CSV con le sole colonne feature",
    batchScenario: "Scenario",
    runBatch: "Esegui inferenza batch",
    batchRunning: "Inferenza batch in corso…",
    batchMissingInput: "Seleziona un CSV e specifica lo scenario.",
    batchSuccess: (rows, scenario, task, model, unit, status, artifact) =>
      `Inferenza completata: ${rows} righe, scenario ${scenario}, task ${task}, modello ${model}, ` +
      `unità ${unit}, stato ${status}, artefatto ${artifact}.`,
    batchFailure: (message) => `Inferenza non riuscita: ${message}`,
    batchPreviewNote: (shown, total) =>
      `Anteprima di ${shown} righe su ${total}; il CSV scaricabile contiene tutti i risultati.`,
    batchTargetUnavailable:
      "Il target non è presente nello scenario o nel CSV: i risultati sono stime del modello, non valori osservati.",
    batchRow: (row) => `Riga ${row}`,
    batchValue: "Valore previsto",
    batchUnit: "Unità",
    batchStatus: "Stato",
    batchModel: "Modello",
    batchArtifact: "Artefatto",
    rulBatchHeading: "Inferenza batch RUL",
    rulBatchCsvFile: "CSV con le sole colonne feature",
    rulBatchScenario: "Scenario",
    runRulBatch: "Esegui inferenza batch RUL",
    rulHorizonBinsLabel: "Fasce orizzonte RUL (JSON, facoltative)",
    rulHorizonBinsDescription:
      "Intervalli [lower, upper), ordinati e contigui da zero; upper null indica +infinito. La fascia finale non specificata viene aggiunta automaticamente.",
    rulHorizonBinsJsonError: "Inserisci un array JSON valido per le fasce RUL.",
    downloadBatchResults: "Scarica risultati CSV",
    temporalCsvImport: "Importa CSV di osservazioni",
    temporalCsvDescription: "Questo flusso importa osservazioni temporali per la consultazione. Non esegue training; i CSV tabellari di training richiedono un profilo distinto.",
    csvFile: "File CSV", scenarioId: "ID scenario", scenarioName: "Nome scenario",
    scenarioType: "Tipo scenario", scenarioOrigin: "Origine scenario",
    csvColumnMapping: "Mapping esplicito delle colonne CSV",
    assetIdColumn: "Colonna asset_id", timestampColumn: "Colonna timestamp",
    signalNameColumn: "Colonna signal_name", valueColumn: "Colonna value",
    sensorIdColumn: "Colonna sensor_id (facoltativa)",
    observationIdColumn: "Colonna observation_id (facoltativa)",
    unitColumn: "Colonna unit (facoltativa)",
    qualityColumn: "Colonna quality_status (facoltativa)",
    timezoneConvention: "Convenzione timezone (necessaria se i timestamp non hanno fuso)",
    workspacePath: (path) => `Workspace locale: ${path}`,
    importCsv: "Importa e salva nel workspace",
    importingCsv: "Importazione CSV in corso…",
    csvImportSuccess: (assets, observations, rejected) => {
      const observationLabel = observations === 1 ? "osservazione valida" : "osservazioni valide";
      return `Import completato: ${assets} asset, ${observations} ${observationLabel}, ${rejected} righe duplicate o non valide escluse.`;
    },
    csvImportFailure: (message) => `Importazione non riuscita: ${message}`,
    tabularCsvImport: "Importa CSV tabellare per training",
    tabularCsvDescription: "Profilo esplicito per classificazione supervisionata: nessuna imputazione, nessun encoding implicito e split dichiarato con seed.",
    tabularCsvFile: "File CSV tabellare",
    featureColumns: "Colonne feature (separate da virgola)",
    targetColumn: "Colonna target",
    groupColumn: "Colonna gruppo/asset (facoltativa)",
    timeColumn: "Colonna tempo (facoltativa)",
    excludedColumns: "Colonne escluse (separate da virgola)",
    labelNature: "Natura delle etichette",
    splitStrategy: "Strategia di split",
    splitSeed: "Seed",
    trainFraction: "Frazione train",
    validationFraction: "Frazione validation",
    testFraction: "Frazione test",
    importTabularCsv: "Importa profilo tabellare",
    importingTabularCsv: "Importazione CSV tabellare in corso…",
    tabularCsvImportSuccess: (rows) => `Import completato: ${rows} righe tabellari validate e salvate nel workspace.`,
    tabularCsvImportFailure: (message) => `Importazione tabellare non riuscita: ${message}`,
    eyebrow: "CONSULTAZIONE OFFLINE", overview: "Panoramica", searchAssets: "Cerca asset",
    scenarioResults: "Risultati scenario", scenarioAlerts: "Segnalazioni scenario",
    assetDetail: "Dettaglio asset", assetResults: "Risultati asset",
    assetAlerts: "Segnalazioni asset", signals: "Segnali", searchSignals: "Cerca segnali",
    scoreHistory: "Andamento degli score",
    scoreNote: "Gli score sono output del modello, non probabilità di guasto o indici di salute.",
    technicalView: "Vista tecnica", modelSelect: "Modello", threshold: "Soglia esplorativa",
    play: "▶ Play", pause: "⏸ Pausa", scenarioTime: "Istante scenario",
    unknown: "Sconosciuto", noAssets: "Nessun asset nello scenario.",
    noScores: "Nessuna serie storica di score visualizzabile con la selezione corrente.",
    noScenarioResults: "Nessun risultato a livello di scenario. I risultati per asset sono nel dettaglio.",
    noScenarioAlerts: "Nessuna segnalazione a livello di scenario. Le segnalazioni per asset sono nel dettaglio.",
    unknownUnit: "unità non nota", sourceText: "Testo originale della sorgente",
    selectedPoint: "Istante selezionato",
    assetStatusNote: "L'assenza di segnalazioni disponibili non dimostra che l'asset sia sano.",
    statusUnavailable: "Non valutabile",
    statusUnavailableReason: "Nessun risultato utilizzabile per la selezione corrente.",
    statusNoAlert: "Nessuna segnalazione disponibile",
    statusAlert: "Segnalazione da verificare",
    thresholdCriterion: (model, limit, window, count) =>
      `${model}: media mobile (fino a ${window} acquisizioni) > ${limit} per ${count} acquisizioni consecutive; soglia esplorativa`,
    noRecords: "Nessun elemento a questo istante.", noSignals: "Nessun segnale disponibile.",
    noSignalMatches: "Nessun segnale corrisponde alla ricerca.",
    noObservation: "Nessuna osservazione a questo istante.",
    noTimeAxis: "Questo scenario non dispone di un asse temporale selezionabile.",
    components: "Componenti", currentValue: "Valore all'istante selezionato",
    unit: "Unità", quality: "Qualità", results: "Risultati", alerts: "Segnalazioni",
    scope: "Ambito", assetScope: "Asset", scenarioScope: "Scenario",
    outputType: "Tipo", output: "Output", origin: "Origine", calibration: "Calibrazione",
    calibrationReference: "Riferimento calibrazione", supported: "Supportato",
    unsupported: "Tipo non supportato", sourceUnavailable: "Risultato di origine non disponibile",
    alertType: "Tipo di segnalazione", criterion: "Criterio", sourceResult: "Risultato di origine",
    rejected: "Elementi esclusi", notices: "Avvisi di validazione",
    rejectedReason: "Motivo", count: "Conteggio", emptyAsset: "Asset senza osservazioni",
    assetSearchLabel: "Asset", signalSearchLabel: "Segnali disponibili",
    score: "Score", label: "Etichetta", flag: "Flag", value: "Valore",
    alertRule: "Regola di soglia", alertConfirmed: "Segnalazione generata dalla regola di soglia.",
    noThresholdAlert: "Nessuna segnalazione generata dalla regola di soglia a questo istante.",
    thresholdNote: "Soglia esplorativa definita dallo scenario; non è una soglia industriale validata.",
    prealarmThreshold: "Indicatore esplorativo", time: "Tempo scenario",
    technicalLimitations: "Metodologia e limiti dichiarati dallo scenario.",
    noDiagnostics: "Nessuna metrica tecnica fornita per questo scenario.",
    report: "Esportazione locale", downloadCsv: "Scarica CSV", downloadTxt: "Scarica TXT",
    noReport: "Nessuna segnalazione disponibile all'istante selezionato.",
    reportReady: "Esporta una copia locale per consultazione; non viene registrata alcuna verifica.",
    reportPaused: "Metti in pausa il replay per esportare i dati correnti.",
    reportTitle: "Esportazione di consultazione",
    exportDisclaimer: "Copia locale di sola consultazione. Non attesta verifica o presa in carico.",
    loadError: "Impossibile caricare lo scenario", metric: "Metrica",
    rejectedReasons: {
      invalid_record: "record non valido", missing_asset_id: "ID asset mancante",
      unknown_asset_id: "ID asset sconosciuto", missing_signal_name: "nome segnale mancante",
      missing_or_invalid_timestamp: "timestamp mancante o non valido",
      timestamp_outside_scenario_timeline: "timestamp fuori dall'asse dello scenario",
      missing_or_invalid_value: "valore mancante o non valido",
      duplicate_observation: "osservazione duplicata", missing_or_invalid_scope: "ambito mancante o non valido",
      scenario_scope_must_not_have_asset_id: "ambito scenario con ID asset",
      missing_output_type: "tipo output mancante", missing_output: "output mancante",
      invalid_timestamp: "timestamp non valido", missing_timestamp: "timestamp mancante",
      invalid_score: "score non valido", invalid_label: "etichetta non valida",
      invalid_flag: "flag non valido", invalid_result_id: "ID risultato non valido",
      duplicate_result_id: "ID risultato duplicato", missing_alert_id: "ID segnalazione mancante",
      duplicate_alert_id: "ID segnalazione duplicato", missing_alert_type: "tipo segnalazione mancante",
      missing_criterion: "criterio mancante",
    },
    noticeReasons: {
      invalid_unit: "unità non valida",
      invalid_quality_status: "stato qualità non valido",
      calibration_not_applicable: "calibrazione non applicabile al tipo di output",
      invalid_calibration_status: "stato di calibrazione non valido",
      missing_calibration_reference: "riferimento di calibrazione mancante",
      source_result_unavailable: "risultato di origine non disponibile",
    },
    recordTypes: { asset: "asset", observation: "osservazione", result: "risultato", alert: "segnalazione" },
    calibrationStatuses: {
      calibrated: "calibrato", not_calibrated: "non calibrato",
      unknown: "sconosciuto", not_applicable: "non applicabile",
    },
    metricNames: {
      precision: "Precisione", recall: "Richiamo", f1_score: "F1",
      training_seconds: "Addestramento (s)", inference_seconds: "Inferenza (s)",
      first_alarm_bearing_1_file: "Primo allarme, file bearing 1",
      healthy_false_alarm_episodes: "Episodi di falso allarme",
    },
  },
  en: {
    language: "Language", scenario: "Scenario", historical: "Historical", simulated: "Simulated",
    maintenanceView: "Maintenance", dataModelsView: "Data and models",
    regressionTestHeading: "Final evaluation",
    regressionRunSelect: "Regression experiment",
    evaluateRegressionTest: "Evaluate on test (once)",
    confirmRegressionTest: "Evaluate the final test set now? It cannot be reused afterward.",
    regressionTestConsumed: "Final test already evaluated",
    regressionTestPending: "final test not evaluated",
    activeArtifact: "Active",
    rollbackArtifact: "Restore previous artifact",
    confirmActivation: (scenario, task, targetType, previous, next, reason) =>
      `Activate for ${scenario} (${task}/${targetType})?\n` +
      `Artifact being replaced: ${previous}\nNew artifact: ${next}\nReason: ${reason}`,
    confirmRollback: (scenario, task, targetType, active, reason) =>
      `Confirm rollback for ${scenario} (${task}/${targetType})?\n` +
      `Artifact being replaced: ${active}\nThe previous compatible artifact from history will be restored.\nReason: ${reason}`,
    activeModelsHeading: "Active models in this scenario",
    activeModelsDescription: "Status is shown per active artifact, task, and target type.",
    noActiveModel: "No active model",
    artifactPrefix: "Artifact",
    manifestDetails: "Technical details",
    manifestVersion: "Manifest version",
    modelVersion: "Engine version",
    serializerVersion: "Serialization format",
    features: "Features",
    targetColumn: "Target",
    split: "Split",
    metrics: "Metrics",
    labelNature: "Provenance / label nature",
    limits: "Declared limits",
    horizonBins: "RUL horizon bins",
    horizonCoverage: "Coverage by bin",
    validationMetrics: "Validation metrics",
    checksum: "SHA-256",
    targetUnit: "Target unit",
    horizon: "Horizon",
    rulCap: "RUL cap",
    activeManifestUnavailable: "The active artifact manifest is unavailable.",
    activeArtifactError: (message) => `Unable to load model status: ${message}`,
    badgeRulIndependent: "RUL with independent test completed",
    badgeRulUnvalidated: "Unvalidated RUL",
    badgeRulProvided: "Declared RUL, not verified",
    badgeRulUnavailable: "RUL unavailable or unverified",
    badgeNumeric: "Numeric estimate",
    badgeSynthetic: "Synthetic data",
    badgeProxy: "Proxy label",
    syntheticDisclaimer: "Does not constitute industrial validation",
    batchHeading: "Batch inference",
    batchCsvFile: "CSV with feature columns only",
    batchScenario: "Scenario",
    runBatch: "Run batch inference",
    batchRunning: "Batch inference in progress…",
    batchMissingInput: "Select a CSV and specify the scenario.",
    batchSuccess: (rows, scenario, task, model, unit, status, artifact) =>
      `Inference complete: ${rows} rows, scenario ${scenario}, task ${task}, model ${model}, ` +
      `unit ${unit}, status ${status}, artifact ${artifact}.`,
    batchFailure: (message) => `Inference failed: ${message}`,
    batchPreviewNote: (shown, total) =>
      `Previewing ${shown} of ${total} rows; the downloadable CSV contains all results.`,
    batchTargetUnavailable:
      "The target is not present in the scenario or CSV: results are model estimates, not observed values.",
    batchRow: (row) => `Row ${row}`,
    batchValue: "Predicted value",
    batchUnit: "Unit",
    batchStatus: "Status",
    batchModel: "Model",
    batchArtifact: "Artifact",
    rulBatchHeading: "RUL batch inference",
    rulBatchCsvFile: "CSV with feature columns only",
    rulBatchScenario: "Scenario",
    runRulBatch: "Run RUL batch inference",
    rulHorizonBinsLabel: "RUL horizon bins (optional JSON)",
    rulHorizonBinsDescription:
      "Intervals [lower, upper), ordered and contiguous from zero; null upper means +infinity. A missing final interval is added automatically.",
    rulHorizonBinsJsonError: "Enter a valid JSON array for RUL horizon bins.",
    downloadBatchResults: "Download CSV results",
    temporalCsvImport: "Import observation CSV",
    temporalCsvDescription: "This flow imports time-series observations for review. It does not train models; tabular training CSVs require a separate profile.",
    csvFile: "CSV file", scenarioId: "Scenario ID", scenarioName: "Scenario name",
    scenarioType: "Scenario type", scenarioOrigin: "Scenario origin",
    csvColumnMapping: "Explicit CSV column mapping",
    assetIdColumn: "asset_id column", timestampColumn: "timestamp column",
    signalNameColumn: "signal_name column", valueColumn: "value column",
    sensorIdColumn: "sensor_id column (optional)",
    observationIdColumn: "observation_id column (optional)",
    unitColumn: "unit column (optional)", qualityColumn: "quality_status column (optional)",
    timezoneConvention: "Timezone convention (required for timezone-naive timestamps)",
    workspacePath: (path) => `Local workspace: ${path}`,
    importCsv: "Import and save to workspace",
    importingCsv: "Importing CSV…",
    csvImportSuccess: (assets, observations, rejected) => {
      const observationLabel = observations === 1 ? "valid observation" : "valid observations";
      const assetLabel = assets === 1 ? "asset" : "assets";
      return `Import complete: ${assets} ${assetLabel}, ${observations} ${observationLabel}, ${rejected} duplicate or invalid rows excluded.`;
    },
    csvImportFailure: (message) => `Import failed: ${message}`,
    tabularCsvImport: "Import tabular CSV for training",
    tabularCsvDescription: "Explicit supervised-classification profile: no imputation, no implicit encoding, and a declared split with seed.",
    tabularCsvFile: "Tabular CSV file",
    featureColumns: "Feature columns (comma-separated)",
    targetColumn: "Target column",
    groupColumn: "Group/asset column (optional)",
    timeColumn: "Time column (optional)",
    excludedColumns: "Excluded columns (comma-separated)",
    labelNature: "Label nature",
    splitStrategy: "Split strategy",
    splitSeed: "Seed",
    trainFraction: "Train fraction",
    validationFraction: "Validation fraction",
    testFraction: "Test fraction",
    importTabularCsv: "Import tabular profile",
    importingTabularCsv: "Importing tabular CSV…",
    tabularCsvImportSuccess: (rows) => `Import complete: ${rows} tabular rows validated and saved to the workspace.`,
    tabularCsvImportFailure: (message) => `Tabular import failed: ${message}`,
    eyebrow: "OFFLINE REVIEW", overview: "Overview", searchAssets: "Search assets",
    scenarioResults: "Scenario results", scenarioAlerts: "Scenario alerts",
    assetDetail: "Asset detail", assetResults: "Asset results", assetAlerts: "Asset alerts",
    signals: "Signals", searchSignals: "Search signals", scoreHistory: "Score history",
    scoreNote: "Scores are model outputs, not failure probabilities or health indices.",
    technicalView: "Technical view", modelSelect: "Model", threshold: "Exploratory threshold",
    play: "▶ Play", pause: "⏸ Pause", scenarioTime: "Scenario time",
    unknown: "Unknown", noAssets: "No assets in this scenario.",
    noScores: "No historical score series can be displayed for the current selection.",
    noScenarioResults: "No scenario-level results. Asset results are shown in the asset detail.",
    noScenarioAlerts: "No scenario-level alerts. Asset alerts are shown in the asset detail.",
    unknownUnit: "unknown unit", sourceText: "Original source text",
    selectedPoint: "Selected time",
    assetStatusNote: "The absence of available alerts does not establish that an asset is healthy.",
    statusUnavailable: "Not assessable",
    statusUnavailableReason: "No usable result for the current selection.",
    statusNoAlert: "No alert available",
    statusAlert: "Alert requires review",
    thresholdCriterion: (model, limit, window, count) =>
      `${model}: moving average (up to ${window} acquisitions) > ${limit} for ${count} consecutive acquisitions; exploratory threshold`,
    noRecords: "No items at this time.", noSignals: "No signals available.",
    noSignalMatches: "No signals match this search.", noObservation: "No observation at this time.",
    noTimeAxis: "This scenario has no selectable time axis.",
    components: "Components", currentValue: "Value at selected time",
    unit: "Unit", quality: "Quality", results: "Results", alerts: "Alerts",
    scope: "Scope", assetScope: "Asset", scenarioScope: "Scenario",
    outputType: "Type", output: "Output", origin: "Origin", calibration: "Calibration",
    calibrationReference: "Calibration reference", supported: "Supported",
    unsupported: "Unsupported output type", sourceUnavailable: "Source result unavailable",
    alertType: "Alert type", criterion: "Criterion", sourceResult: "Source result",
    rejected: "Rejected items", notices: "Validation notices", rejectedReason: "Reason", count: "Count",
    emptyAsset: "Asset has no observations", assetSearchLabel: "Assets",
    signalSearchLabel: "Available signals", score: "Score", label: "Label", flag: "Flag",
    value: "Value", alertRule: "Threshold rule",
    alertConfirmed: "Alert generated by the threshold rule.",
    noThresholdAlert: "No threshold-rule alert at this time.",
    thresholdNote: "Exploratory threshold declared by the scenario; not an industrially validated limit.",
    prealarmThreshold: "Exploratory indicator", time: "Scenario time",
    technicalLimitations: "Methodology and limitations declared by the scenario.",
    noDiagnostics: "No technical metrics provided for this scenario.",
    report: "Local export", downloadCsv: "Download CSV", downloadTxt: "Download TXT",
    noReport: "No alert available at the selected time.",
    reportReady: "Export a local copy for review; no verification is recorded.",
    reportPaused: "Pause replay to export the current data.",
    reportTitle: "Review export",
    exportDisclaimer: "Local copy for review only. It does not record verification or acknowledgement.",
    loadError: "Unable to load scenario", metric: "Metric",
    rejectedReasons: {
      invalid_record: "invalid record", missing_asset_id: "missing asset ID",
      unknown_asset_id: "unknown asset ID", missing_signal_name: "missing signal name",
      missing_or_invalid_timestamp: "missing or invalid timestamp",
      timestamp_outside_scenario_timeline: "timestamp outside scenario timeline",
      missing_or_invalid_value: "missing or invalid value",
      duplicate_observation: "duplicate observation", missing_or_invalid_scope: "missing or invalid scope",
      scenario_scope_must_not_have_asset_id: "scenario scope has asset ID",
      missing_output_type: "missing output type", missing_output: "missing output",
      invalid_timestamp: "invalid timestamp", missing_timestamp: "missing timestamp",
      invalid_score: "invalid score", invalid_label: "invalid label",
      invalid_flag: "invalid flag", invalid_result_id: "invalid result ID",
      duplicate_result_id: "duplicate result ID", missing_alert_id: "missing alert ID",
      duplicate_alert_id: "duplicate alert ID", missing_alert_type: "missing alert type",
      missing_criterion: "missing criterion",
    },
    noticeReasons: {
      invalid_unit: "invalid unit", invalid_quality_status: "invalid quality status",
      calibration_not_applicable: "calibration is not applicable to this output type",
      invalid_calibration_status: "invalid calibration status",
      missing_calibration_reference: "missing calibration reference",
      source_result_unavailable: "source result unavailable",
    },
    recordTypes: { asset: "asset", observation: "observation", result: "result", alert: "alert" },
    calibrationStatuses: {
      calibrated: "calibrated", not_calibrated: "not calibrated",
      unknown: "unknown", not_applicable: "not applicable",
    },
    metricNames: {
      precision: "Precision", recall: "Recall", f1_score: "F1",
      training_seconds: "Training (s)", inference_seconds: "Inference (s)",
      first_alarm_bearing_1_file: "First alert, bearing 1 file",
      healthy_false_alarm_episodes: "False alert episodes",
    },
  },
  zh: {
    language: "语言", scenario: "场景", historical: "历史", simulated: "模拟",
    maintenanceView: "维护", dataModelsView: "数据与模型",
    regressionTestHeading: "最终评估",
    regressionRunSelect: "回归实验",
    evaluateRegressionTest: "在测试集上评估（仅一次）",
    confirmRegressionTest: "现在进行最终测试集评估吗？此后不能再次使用该测试集。",
    regressionTestConsumed: "最终测试已评估",
    regressionTestPending: "最终测试未评估",
    activeArtifact: "已启用",
    rollbackArtifact: "恢复先前模型",
    confirmActivation: (scenario, task, targetType, previous, next, reason) =>
      `为 ${scenario}（${task}/${targetType}）启用模型吗？\n` +
      `将替换：${previous}\n新模型：${next}\n原因：${reason}`,
    confirmRollback: (scenario, task, targetType, active, reason) =>
      `确认回滚 ${scenario}（${task}/${targetType}）吗？\n` +
      `将替换：${active}\n将从历史记录恢复先前兼容的模型。\n原因：${reason}`,
    activeModelsHeading: "此场景中的活动模型",
    activeModelsDescription: "按活动模型、任务和目标类型显示状态。",
    noActiveModel: "没有活动模型",
    artifactPrefix: "模型",
    manifestDetails: "技术详情",
    manifestVersion: "清单版本",
    modelVersion: "引擎版本",
    serializerVersion: "序列化格式",
    features: "特征",
    targetColumn: "目标",
    split: "数据划分",
    metrics: "指标",
    labelNature: "来源 / 标签性质",
    limits: "声明的限制",
    horizonBins: "RUL 时间范围分箱",
    horizonCoverage: "分箱覆盖率",
    validationMetrics: "验证指标",
    checksum: "SHA-256",
    targetUnit: "目标单位",
    horizon: "时间范围",
    rulCap: "RUL 上限",
    activeManifestUnavailable: "活动模型的清单不可用。",
    activeArtifactError: (message) => `无法加载模型状态：${message}`,
    badgeRulIndependent: "已完成独立测试的 RUL",
    badgeRulUnvalidated: "未经验证的 RUL",
    badgeRulProvided: "已声明的 RUL，未经核实",
    badgeRulUnavailable: "RUL 不可用或未经核实",
    badgeNumeric: "数值估计",
    badgeSynthetic: "合成数据",
    badgeProxy: "代理标签",
    syntheticDisclaimer: "不构成工业验证",
    batchHeading: "批量推理",
    batchCsvFile: "仅包含特征列的 CSV",
    batchScenario: "场景",
    runBatch: "运行批量推理",
    batchRunning: "正在进行批量推理…",
    batchMissingInput: "请选择 CSV 并指定场景。",
    batchSuccess: (rows, scenario, task, model, unit, status, artifact) =>
      `推理完成：${rows} 行，场景 ${scenario}，任务 ${task}，模型 ${model}，` +
      `单位 ${unit}，状态 ${status}，模型 ${artifact}。`,
    batchFailure: (message) => `推理失败：${message}`,
    batchPreviewNote: (shown, total) =>
      `显示 ${total} 行中的 ${shown} 行预览；可下载 CSV 包含全部结果。`,
    batchTargetUnavailable:
      "场景或 CSV 中不包含目标值：结果是模型估计值，而非观测值。",
    batchRow: (row) => `第 ${row} 行`,
    batchValue: "预测值",
    batchUnit: "单位",
    batchStatus: "状态",
    batchModel: "模型",
    batchArtifact: "模型",
    rulBatchHeading: "RUL 批量推理",
    rulBatchCsvFile: "仅包含特征列的 CSV",
    rulBatchScenario: "场景",
    runRulBatch: "运行 RUL 批量推理",
    rulHorizonBinsLabel: "RUL 时间范围分箱（可选 JSON）",
    rulHorizonBinsDescription:
      "区间采用 [lower, upper)，从零开始按顺序连续排列；upper 为 null 表示正无穷。未指定的末尾区间会自动添加。",
    rulHorizonBinsJsonError: "请输入有效的 RUL 分箱 JSON 数组。",
    downloadBatchResults: "下载 CSV 结果",
    temporalCsvImport: "导入观测 CSV",
    temporalCsvDescription: "此流程导入用于查看的时序观测数据，不执行模型训练；表格训练 CSV 需要单独的数据配置。",
    csvFile: "CSV 文件", scenarioId: "场景 ID", scenarioName: "场景名称",
    scenarioType: "场景类型", scenarioOrigin: "场景来源",
    csvColumnMapping: "显式 CSV 列映射",
    assetIdColumn: "asset_id 列", timestampColumn: "timestamp 列",
    signalNameColumn: "signal_name 列", valueColumn: "value 列",
    sensorIdColumn: "sensor_id 列（可选）",
    observationIdColumn: "observation_id 列（可选）",
    unitColumn: "unit 列（可选）", qualityColumn: "quality_status 列（可选）",
    timezoneConvention: "时区约定（无时区时间戳必填）",
    workspacePath: (path) => `本地工作区：${path}`,
    importCsv: "导入并保存到工作区",
    importingCsv: "正在导入 CSV…",
    csvImportSuccess: (assets, observations, rejected) =>
      `导入完成：${assets} 个资产，${observations} 条有效观测，排除 ${rejected} 条重复或无效记录。`,
    csvImportFailure: (message) => `导入失败：${message}`,
    tabularCsvImport: "导入用于训练的表格 CSV",
    tabularCsvDescription: "监督分类的显式配置：不自动补值、不隐式编码，并使用带种子的声明式划分。",
    tabularCsvFile: "表格 CSV 文件",
    featureColumns: "特征列（逗号分隔）",
    targetColumn: "目标列",
    groupColumn: "分组/资产列（可选）",
    timeColumn: "时间列（可选）",
    excludedColumns: "排除列（逗号分隔）",
    labelNature: "标签性质",
    splitStrategy: "划分策略",
    splitSeed: "随机种子",
    trainFraction: "训练比例",
    validationFraction: "验证比例",
    testFraction: "测试比例",
    importTabularCsv: "导入表格配置",
    importingTabularCsv: "正在导入表格 CSV…",
    tabularCsvImportSuccess: (rows) => `导入完成：已验证并保存 ${rows} 行表格数据。`,
    tabularCsvImportFailure: (message) => `表格导入失败：${message}`,
    eyebrow: "离线查看", overview: "概览", searchAssets: "搜索资产",
    scenarioResults: "场景结果", scenarioAlerts: "场景提示",
    assetDetail: "资产详情", assetResults: "资产结果", assetAlerts: "资产提示",
    signals: "信号", searchSignals: "搜索信号", scoreHistory: "分数历史",
    scoreNote: "分数是模型输出，不是故障概率或健康指数。",
    technicalView: "技术视图", modelSelect: "模型", threshold: "探索性阈值",
    play: "▶ 播放", pause: "⏸ 暂停", scenarioTime: "场景时间",
    unknown: "未知", noAssets: "此场景中没有资产。",
    noScores: "当前选择没有可显示的历史分数序列。",
    noScenarioResults: "没有场景级结果。资产结果显示在资产详情中。",
    noScenarioAlerts: "没有场景级提示。资产提示显示在资产详情中。",
    unknownUnit: "单位未知", sourceText: "来源原文",
    selectedPoint: "所选时间",
    assetStatusNote: "没有可用提示并不表示资产健康。",
    statusUnavailable: "无法评估",
    statusUnavailableReason: "当前选择没有可用结果。",
    statusNoAlert: "没有可用提示",
    statusAlert: "提示需要复核",
    thresholdCriterion: (model, limit, window, count) =>
      `${model}：移动平均值（最多 ${window} 次采集）连续 ${count} 次大于 ${limit}；探索性阈值`,
    noRecords: "此时没有数据项。", noSignals: "没有可用信号。",
    noSignalMatches: "没有符合搜索条件的信号。", noObservation: "此时没有观测值。",
    noTimeAxis: "此场景没有可选择的时间轴。",
    components: "组件", currentValue: "所选时刻的值",
    unit: "单位", quality: "质量", results: "结果", alerts: "提示",
    scope: "范围", assetScope: "资产", scenarioScope: "场景",
    outputType: "类型", output: "输出", origin: "来源", calibration: "校准状态",
    calibrationReference: "校准参考", supported: "支持", unsupported: "不支持的输出类型",
    sourceUnavailable: "来源结果不可用", alertType: "提示类型", criterion: "条件",
    sourceResult: "来源结果", rejected: "已排除项", notices: "验证提示",
    rejectedReason: "原因", count: "数量", emptyAsset: "资产没有观测值",
    assetSearchLabel: "资产", signalSearchLabel: "可用信号",
    score: "分数", label: "标签", flag: "标记", value: "值",
    alertRule: "阈值规则", alertConfirmed: "阈值规则生成了提示。",
    noThresholdAlert: "此时没有阈值规则提示。",
    thresholdNote: "场景声明的探索性阈值；不是经过工业验证的限值。",
    prealarmThreshold: "探索性指标", time: "场景时间",
    technicalLimitations: "场景声明的方法与限制。",
    noDiagnostics: "此场景未提供技术指标。",
    report: "本地导出", downloadCsv: "下载 CSV", downloadTxt: "下载 TXT",
    noReport: "所选时刻没有可导出的提示。",
    reportReady: "导出本地查看副本；不会记录验证操作。",
    reportPaused: "暂停回放后导出当前数据。",
    reportTitle: "查看数据导出",
    exportDisclaimer: "仅供查看的本地副本，不记录验证或确认。",
    loadError: "无法加载场景", metric: "指标",
    rejectedReasons: {
      invalid_record: "记录无效", missing_asset_id: "缺少资产 ID",
      unknown_asset_id: "未知资产 ID", missing_signal_name: "缺少信号名称",
      missing_or_invalid_timestamp: "时间戳缺失或无效",
      timestamp_outside_scenario_timeline: "时间戳超出场景时间轴",
      missing_or_invalid_value: "值缺失或无效", duplicate_observation: "重复观测",
      missing_or_invalid_scope: "范围缺失或无效",
      scenario_scope_must_not_have_asset_id: "场景范围不应包含资产 ID",
      missing_output_type: "缺少输出类型", missing_output: "缺少输出",
      invalid_timestamp: "时间戳无效", missing_timestamp: "缺少时间戳",
      invalid_score: "分数无效", invalid_label: "标签无效",
      invalid_flag: "标记无效", invalid_result_id: "结果 ID 无效",
      duplicate_result_id: "结果 ID 重复", missing_alert_id: "缺少提示 ID",
      duplicate_alert_id: "提示 ID 重复", missing_alert_type: "缺少提示类型",
      missing_criterion: "缺少条件",
    },
    noticeReasons: {
      invalid_unit: "单位无效", invalid_quality_status: "质量状态无效",
      calibration_not_applicable: "此输出类型不适用校准",
      invalid_calibration_status: "校准状态无效",
      missing_calibration_reference: "缺少校准参考",
      source_result_unavailable: "来源结果不可用",
    },
    recordTypes: { asset: "资产", observation: "观测", result: "结果", alert: "提示" },
    calibrationStatuses: {
      calibrated: "已校准", not_calibrated: "未校准",
      unknown: "未知", not_applicable: "不适用",
    },
    metricNames: {
      precision: "精确率", recall: "召回率", f1_score: "F1",
      training_seconds: "训练（秒）", inference_seconds: "推理（秒）",
      first_alarm_bearing_1_file: "轴承 1 首次提示文件",
      healthy_false_alarm_episodes: "误报次数",
    },
  },
};

const $ = (id) => document.getElementById(id);
const palette = ["#4da3ff", "#b58cff", "#36c6b5", "#ff9f68", "#e76ca8", "#91c66b"];
let data = null;
let language = "it";
let selectedAssetId = null;
let selectedSignal = null;
let activeModel = null;
let threshold = null;
let position = 0;
let timer = null;
let scenarioRequest = 0;
let workspaceRootText = null;
let activeArtifactCatalog = { active: {} };
let artifactCatalogEntries = [];
let csvImportStatus = null;
let tabularCsvImportStatus = null;
let scoresByModelAndAsset = new Map();
let resultsById = new Map();
let scoreResultsByAssetModelTime = new Map();

function scoreResultKey(modelId, assetId, timestamp) {
  return `${modelId}\u0000${assetId}\u0000${timestamp}`;
}

function t() { return translations[language]; }
function list(value) { return Array.isArray(value) ? value : []; }
function text(value, fallback = t().unknown) {
  return value === null || value === undefined || value === "" ? fallback : String(value);
}
function formatValue(value) {
  if (typeof value === "number") return Number.isInteger(value) ? String(value) : value.toPrecision(5);
  if (typeof value === "boolean") return String(value);
  return text(value);
}
function selectedTimestamp() {
  return data?.scenario.timeline.timestamps[position] ?? null;
}
function assetName(asset) {
  return text(asset.asset_name, asset.asset_id);
}
function assetLabel(asset) {
  const name = assetName(asset);
  return name === asset.asset_id ? asset.asset_id : `${name} · ${asset.asset_id}`;
}
function scoreAt(assetId, modelId, index) {
  return scoresByModelAndAsset.get(`${modelId}\u0000${assetId}`)?.[index] ?? null;
}
function smoothedScores(assetId, modelId) {
  const times = data.scenario.timeline.timestamps;
  const windowSize = Number(data.controls?.score_alarm_rule?.rolling_window) || 1;
  const previous = [];
  return times.map((_, index) => {
    const value = scoreAt(assetId, modelId, index);
    if (value === null || !Number.isFinite(value)) {
      previous.length = 0;
      return null;
    }
    previous.push(value);
    if (previous.length > windowSize) previous.shift();
    return previous.reduce((sum, item) => sum + item, 0) / previous.length;
  });
}
function derivedAlertAt(assetId, index) {
  const rule = data.controls?.score_alarm_rule;
  if (!rule || !activeModel || !Number.isFinite(threshold)) return false;
  const confirmationCount = Math.max(1, Number(rule.confirmation_count) || 1);
  const values = smoothedScores(assetId, activeModel);
  let count = 0;
  for (let cursor = 0; cursor <= index; cursor += 1) {
    const value = values[cursor];
    count = value !== null && value > threshold ? count + 1 : 0;
  }
  return count >= confirmationCount;
}
function currentAlerts(assetId = null) {
  const timestamp = selectedTimestamp();
  const explicit = list(data.alerts).filter((alert) =>
    (timestamp === null || alert.timestamp === timestamp)
    && alert.scope === "asset"
    && alert.asset_id === assetId
  );
  const generated = assetId && derivedAlertAt(assetId, position)
    ? [{
      alert_id: `threshold:${assetId}:${activeModel}:${position}`,
      scope: "asset",
      asset_id: assetId,
      timestamp,
      alert_type: "score_threshold_confirmation",
      criterion: t().thresholdCriterion(
        modelName(activeModel),
        threshold,
        Number(data.controls.score_alarm_rule.rolling_window) || 1,
        Math.max(1, Number(data.controls.score_alarm_rule.confirmation_count) || 1)
      ),
      source_result_id: scoreResultsByAssetModelTime
        .get(scoreResultKey(activeModel, assetId, timestamp))?.result_id,
      generated: true,
    }]
    : [];
  return [...explicit, ...generated];
}
function relevantResults(scope, assetId = null) {
  const timestamp = selectedTimestamp();
  return list(data.results).filter((result) =>
    result.scope === scope
    && (scope !== "asset" || result.asset_id === assetId)
    && (timestamp === null || !result.timestamp || result.timestamp === timestamp)
  );
}
function selectedAsset() {
  return list(data?.assets).find((asset) => asset.asset_id === selectedAssetId) ?? null;
}
function observationSeries(assetId, signalName) {
  const timestamps = data.scenario.timeline.timestamps;
  const rows = list(data.observations).filter((row) =>
    row.asset_id === assetId && row.signal_name === signalName
  );
  const byTime = new Map(rows.map((row) => [row.timestamp, row]));
  return timestamps.map((timestamp) => byTime.get(timestamp) ?? null);
}
function setLanguage() {
  language = $("language").value;
  document.documentElement.lang = language;
  for (const node of document.querySelectorAll("[data-text]")) {
    const translated = t()[node.dataset.text];
    if (translated) node.textContent = translated;
  }
  if (workspaceRootText !== null) {
    $("workspace-path").textContent = t().workspacePath(workspaceRootText);
  }
  renderCsvImportStatus();
  if (data) render();
}

function showEmpty(container, message) {
  const paragraph = document.createElement("p");
  paragraph.className = "muted";
  paragraph.textContent = message;
  container.replaceChildren(paragraph);
}

function appendRecord(container, heading, entries) {
  const article = document.createElement("article");
  article.className = "record";
  const title = document.createElement("strong");
  title.textContent = heading;
  article.append(title);
  for (const [label, value] of entries) {
    const line = document.createElement("span");
    line.textContent = `${label}: ${value}`;
    article.append(line);
  }
  container.append(article);
}

function outputTypeName(outputType) {
  return t()[outputType] ?? outputType ?? t().unknown;
}
function calibrationName(status) {
  return t().calibrationStatuses[status] ?? text(status);
}
function modelName(modelId) {
  const option = list(data.controls?.model_options)
    .find((item) => item.model_id === modelId);
  return text(option?.display_name, modelId);
}

function renderValidation() {
  const container = $("validation-summary");
  const validation = data.validation ?? {};
  const rejected = Number(validation.rejected_count) || 0;
  const notices = Number(validation.notice_count) || 0;
  const unsupported = Number(validation.unsupported_results_count) || 0;
  if (!rejected && !notices && !unsupported) {
    container.hidden = true;
    container.replaceChildren();
    return;
  }
  container.hidden = false;
  container.replaceChildren();
  if (rejected) {
    const heading = document.createElement("strong");
    heading.textContent = `${t().rejected}: ${rejected}`;
    container.append(heading);
    const reasons = document.createElement("ul");
    for (const item of list(validation.rejected_by_reason)) {
      const line = document.createElement("li");
      const localized = t().rejectedReasons[item.reason] ?? item.reason;
      line.textContent = `${t().recordTypes[item.record_type] ?? item.record_type} — ${localized}: ${item.count}`;
      reasons.append(line);
    }
    container.append(reasons);
  }
  if (notices) {
    const notice = document.createElement("p");
    notice.textContent = `${t().notices}: ${notices}`;
    container.append(notice);
    for (const item of list(validation.notices)) {
      const line = document.createElement("p");
      line.className = "muted";
      const localizedReason = t().noticeReasons[item.reason] ?? item.reason;
      line.textContent = `${t().recordTypes[item.record_type] ?? item.record_type} — ${localizedReason}: ${item.count}`;
      container.append(line);
    }
  }
  if (unsupported) {
    const line = document.createElement("p");
    line.textContent = `${t().unsupported}: ${unsupported}`;
    container.append(line);
  }
}

function renderAssetList() {
  const container = $("asset-list");
  const focusedAsset = container.contains(document.activeElement)
    ? document.activeElement.dataset.assetId
    : null;
  const query = $("asset-search").value.trim().toLocaleLowerCase();
  const assets = list(data.assets).filter((asset) =>
    `${asset.asset_id} ${asset.asset_name ?? ""}`.toLocaleLowerCase().includes(query)
  );
  if (!assets.length) {
    showEmpty(container, t().noAssets);
    return;
  }
  const buttons = assets.map((asset) => {
    const alerts = currentAlerts(asset.asset_id);
    const hasResult = relevantResults("asset", asset.asset_id).some((result) =>
      result.supported !== false
      && (!activeModel || !result.model_id || result.model_id === activeModel)
      && (!data.controls?.score_alarm_rule
        || (result.output_type === "score" && activeModel && result.model_id === activeModel))
    );
    const state = alerts.length ? "alert" : hasResult ? "no-alert" : "unavailable";
    const button = document.createElement("button");
    button.type = "button";
    button.className = `asset-option ${state}`;
    button.dataset.assetId = asset.asset_id;
    button.setAttribute("aria-pressed", String(asset.asset_id === selectedAssetId));
    const name = document.createElement("strong");
    name.textContent = assetLabel(asset);
    const status = document.createElement("span");
    status.className = `asset-indicator ${state}`;
    status.textContent = state === "alert"
      ? t().statusAlert
      : state === "no-alert" ? t().statusNoAlert : t().statusUnavailable;
    button.append(name, status);
    if (state === "unavailable") {
      const reason = document.createElement("span");
      reason.className = "asset-status-detail";
      reason.textContent = t().statusUnavailableReason;
      button.append(reason);
    }
    for (const alert of alerts) {
      const detail = document.createElement("span");
      detail.className = "asset-status-detail";
      detail.textContent = `${t().criterion}: ${alert.criterion} · ${t().time}: ${text(alert.timestamp)}`;
      button.append(detail);
    }
    button.addEventListener("click", () => {
      selectedAssetId = asset.asset_id;
      const signals = availableSignals(asset.asset_id);
      selectedSignal = signals[0] ?? null;
      render();
    });
    return button;
  });
  container.replaceChildren(...buttons);
  if (focusedAsset) {
    buttons.find((button) => button.dataset.assetId === focusedAsset)?.focus({ preventScroll: true });
  }
}

function renderScenarioRecords() {
  const resultContainer = $("scenario-results");
  const scenarioResults = relevantResults("scenario");
  resultContainer.replaceChildren();
  if (!scenarioResults.length) showEmpty(resultContainer, t().noScenarioResults);
  for (const result of scenarioResults) {
    const entries = [
      [t().output, result.supported === false ? t().unsupported : formatValue(result.output)],
      [t().origin, text(result.origin)],
      [t().calibration, calibrationName(result.calibration_status)],
    ];
    if (result.model_id) entries.push([t().modelSelect, modelName(result.model_id)]);
    appendRecord(resultContainer, outputTypeName(result.output_type), entries);
  }

  const alertContainer = $("scenario-alerts");
  const scenarioAlerts = list(data.alerts).filter((alert) =>
    alert.scope === "scenario"
    && (!selectedTimestamp() || alert.timestamp === selectedTimestamp())
  );
  alertContainer.replaceChildren();
  if (!scenarioAlerts.length) showEmpty(alertContainer, t().noScenarioAlerts);
  for (const alert of scenarioAlerts) {
    const details = [
      [t().alertType, text(alert.alert_type)],
      [t().criterion, text(alert.criterion)],
    ];
    if (alert.source_result_unavailable) {
      details.push([t().sourceResult, t().sourceUnavailable]);
    } else if (alert.source_result_id) {
      details.push([t().sourceResult, alert.source_result_id]);
    }
    appendRecord(alertContainer, text(alert.alert_type), details);
  }
}

function renderAssetDetail() {
  const asset = selectedAsset();
  const summary = $("asset-summary");
  const resultContainer = $("asset-results");
  const alertContainer = $("asset-alerts");
  if (!asset) {
    summary.replaceChildren();
    showEmpty(resultContainer, t().noRecords);
    showEmpty(alertContainer, t().noRecords);
    return;
  }
  const componentNames = list(asset.components);
  const signals = availableSignals(asset.asset_id);
  const title = document.createElement("h3");
  title.textContent = assetLabel(asset);
  const componentLine = document.createElement("p");
  componentLine.className = "muted";
  componentLine.textContent = `${t().components}: ${componentNames.length ? componentNames.join(", ") : t().unknown}`;
  const observationsLine = document.createElement("p");
  observationsLine.className = "muted";
  observationsLine.textContent = signals.length ? `${signals.length} ${t().signals}` : t().emptyAsset;
  summary.replaceChildren(title, componentLine, observationsLine);

  const results = relevantResults("asset", asset.asset_id);
  resultContainer.replaceChildren();
  if (!results.length) showEmpty(resultContainer, t().noRecords);
  for (const result of results) {
    const entries = [
      [t().output, result.supported === false ? t().unsupported : formatValue(result.output)],
      [t().origin, text(result.origin)],
      [t().calibration, calibrationName(result.calibration_status)],
    ];
    if (result.model_id) entries.push([t().modelSelect, modelName(result.model_id)]);
    if (result.calibration_reference) {
      entries.push([t().calibrationReference, text(result.calibration_reference)]);
    }
    if (result.timestamp) entries.push([t().time, result.timestamp]);
    appendRecord(resultContainer, outputTypeName(result.output_type), entries);
  }

  const alerts = currentAlerts(asset.asset_id);
  alertContainer.replaceChildren();
  if (!alerts.length) showEmpty(alertContainer, t().noRecords);
  for (const alert of alerts) {
    const entries = [
      [t().scope, alert.scope === "scenario" ? t().scenarioScope : t().assetScope],
      [t().alertType, text(alert.alert_type)],
      [t().criterion, text(alert.criterion)],
    ];
    if (alert.source_result_unavailable) {
      entries.push([t().sourceResult, t().sourceUnavailable]);
    } else if (alert.source_result_id) {
      entries.push([t().sourceResult, alert.source_result_id]);
    }
    if (alert.generated) entries.push([t().origin, t().alertRule]);
    appendRecord(alertContainer, text(alert.alert_type), entries);
  }
}

function availableSignals(assetId) {
  return [...new Set(list(data.observations)
    .filter((row) => row.asset_id === assetId)
    .map((row) => row.signal_name))]
    .sort((left, right) => left.localeCompare(right));
}

function renderSignalExplorer() {
  const asset = selectedAsset();
  const listContainer = $("signal-list");
  if (!asset) {
    showEmpty(listContainer, t().noSignals);
    $("signal-caption").textContent = "";
    return;
  }
  const query = $("signal-search").value.trim().toLocaleLowerCase();
  const signals = availableSignals(asset.asset_id);
  const matches = signals.filter((name) => name.toLocaleLowerCase().includes(query));
  if (!signals.length) {
    showEmpty(listContainer, t().noSignals);
    selectedSignal = null;
    $("signal-caption").textContent = t().noObservation;
    return;
  }
  if (!matches.length) {
    showEmpty(listContainer, t().noSignalMatches);
    selectedSignal = null;
    $("signal-caption").textContent = "";
    return;
  }
  if (!matches.includes(selectedSignal)) selectedSignal = matches[0];
  const buttons = matches.map((signalName) => {
    const button = document.createElement("button");
    button.type = "button";
    button.className = "signal-option";
    button.textContent = signalName;
    button.setAttribute("aria-pressed", String(signalName === selectedSignal));
    button.addEventListener("click", () => {
      selectedSignal = signalName;
      renderSignalExplorer();
      drawSignalChart();
    });
    return button;
  });
  listContainer.replaceChildren(...buttons);

  const rows = observationSeries(asset.asset_id, selectedSignal);
  if (!data.scenario.timeline.timestamps.length) {
    const first = list(data.observations).find((row) =>
      row.asset_id === asset.asset_id && row.signal_name === selectedSignal
    );
    $("signal-caption").textContent = first
      ? `${selectedSignal} · ${t().value}: ${formatValue(first.value)} (${first.unit || t().unknownUnit})`
      : t().noObservation;
    return;
  }
  const current = rows[position];
  $("signal-caption").textContent = current
    ? `${selectedSignal} · ${t().currentValue}: ${formatValue(current.value)} (${current.unit || t().unknownUnit}) · ${t().quality}: ${current.quality_status === "unknown" ? t().unknown : text(current.quality_status)}`
    : `${selectedSignal} · ${t().currentValue}: ${t().noObservation}`;
}

function renderTimeControls() {
  const scenario = data.scenario;
  const timestamps = list(scenario.timeline.timestamps);
  const modelOptions = list(data.controls?.model_options);
  const hasModels = modelOptions.length > 0;
  const hasThresholdRule = hasModels && Boolean(data.controls?.score_alarm_rule);
  const timelineAvailable = scenario.timeline.kind === "global" && timestamps.length > 0;
  $("replay-controls").hidden = !hasModels && !timelineAvailable;

  const modelSelect = $("model-select");
  const thresholdControl = $("threshold");
  const modelLabel = document.querySelector('label[for="model-select"]');
  const thresholdLabel = document.querySelector('label[for="threshold"]');
  if (modelLabel) modelLabel.hidden = !hasModels;
  if (thresholdLabel) thresholdLabel.hidden = !hasThresholdRule;
  modelSelect.hidden = !hasModels;
  $("threshold-value").hidden = !hasThresholdRule;
  thresholdControl.hidden = !hasThresholdRule;
  modelSelect.disabled = !hasModels;
  thresholdControl.disabled = !hasThresholdRule;
  $("threshold-note").hidden = !hasThresholdRule;
  $("play").hidden = !timelineAvailable;
  $("play").textContent = timer ? t().pause : t().play;
  $("position").hidden = !timelineAvailable;
  const positionLabel = document.querySelector('label[for="position"]');
  if (positionLabel) positionLabel.hidden = !timelineAvailable;
  $("position").disabled = !timelineAvailable;
  $("play").disabled = !timelineAvailable;
  if (timelineAvailable) {
    position = Math.min(position, timestamps.length - 1);
    $("position").max = String(timestamps.length);
    $("position").value = String(position + 1);
    $("position-value").textContent = `${position + 1} / ${timestamps.length}`;
    $("timestamp").textContent = `${t().scenarioTime}: ${timestamps[position]}`;
  } else {
    $("timestamp").textContent = t().noTimeAxis;
  }
}

function renderScenarioHeader() {
  const scenario = data.scenario;
  $("scenario-title").textContent = text(scenario.scenario_name, scenario.scenario_id);
  $("scenario-origin").textContent = text(scenario.scenario_origin);
  $("scenario-type").textContent = t()[scenario.scenario_type] ?? scenario.scenario_type;
  const limitations = list(scenario.limitations);
  const banner = $("scenario-limitations");
  banner.hidden = limitations.length === 0;
  banner.textContent = `${t().sourceText}: ${limitations.join(" ")}`;
  $("technical-limitations").textContent = limitations.length
    ? `${t().technicalLimitations} ${t().sourceText}: ${limitations.join(" ")}`
    : t().technicalLimitations;
}

function renderDiagnostics() {
  const container = $("diagnostic-metrics");
  const models = data.diagnostics?.models ?? {};
  const modelIds = Object.keys(models);
  const numericKeys = [...new Set(modelIds.flatMap((id) =>
    Object.entries(models[id] ?? {})
      .filter(([, value]) => typeof value === "number" && Number.isFinite(value))
      .map(([key]) => key)
  ))];
  if (!modelIds.length || !numericKeys.length) {
    showEmpty(container, t().noDiagnostics);
    return;
  }
  const context = data.diagnostics?.context;
  const displayNames = new Map(list(data.controls?.model_options)
    .map((item) => [item.model_id, item.display_name]));
  const table = document.createElement("table");
  const head = document.createElement("thead");
  const headingRow = document.createElement("tr");
  for (const label of [t().modelSelect, ...numericKeys.map((key) => t().metricNames[key] ?? key)]) {
    const cell = document.createElement("th");
    cell.textContent = label;
    headingRow.append(cell);
  }
  head.append(headingRow);
  const body = document.createElement("tbody");
  for (const modelId of modelIds) {
    const row = document.createElement("tr");
    const nameCell = document.createElement("td");
    nameCell.textContent = text(displayNames.get(modelId), modelId);
    row.append(nameCell);
    for (const key of numericKeys) {
      const cell = document.createElement("td");
      const value = models[modelId][key];
      cell.textContent = typeof value === "number" && Number.isFinite(value)
        ? value.toPrecision(4)
        : "—";
      row.append(cell);
    }
    body.append(row);
  }
  table.append(head, body);
  if (typeof context === "string" && context) {
    const description = document.createElement("p");
    description.className = "muted";
    description.textContent = `${t().sourceText}: ${context}`;
    container.replaceChildren(description, table);
  } else {
    container.replaceChildren(table);
  }
}

function commonLayout() {
  return {
    paper_bgcolor: "#0e1117",
    plot_bgcolor: "#151a22",
    font: { color: "#dce4ef" },
    margin: { l: 58, r: 18, t: 55, b: 85 },
    legend: { orientation: "h", y: 1.15 },
    hovermode: "x unified",
    xaxis: {
      type: "date", gridcolor: "#28313d", title: { text: t().time, standoff: 12 },
      tickformat: "%Y-%m-%d<br>%H:%M", tickangle: 0, nticks: 3, automargin: true,
    },
    yaxis: { gridcolor: "#28313d" },
  };
}

function drawScoreChart() {
  const timestamps = data.scenario.timeline.timestamps;
  const assets = list(data.assets);
  const modelIds = activeModel ? [activeModel] : [];
  const traces = [];
  assets.forEach((asset, index) => {
    for (const modelId of modelIds) {
      const scores = timestamps.map((_, timeIndex) => scoreAt(asset.asset_id, modelId, timeIndex));
      if (scores.every((value) => value === null)) continue;
      traces.push({
        x: timestamps,
        y: scores,
        type: "scatter",
        mode: "lines",
        name: assetName(asset),
        connectgaps: false,
        line: { color: palette[index % palette.length], width: 2 },
        hovertemplate: `%{x}<br>%{y:.5f}<extra>%{fullData.name}</extra>`,
      });
    }
  });
  const chart = $("score-chart");
  $("score-empty").hidden = traces.length > 0;
  $("score-empty").textContent = traces.length ? "" : t().noScores;
  chart.hidden = traces.length === 0;
  if (!traces.length) {
    if (chart.classList.contains("js-plotly-plot")) Plotly.purge(chart);
    return;
  }
  const layout = commonLayout();
  layout.yaxis = { ...layout.yaxis, title: { text: t().score } };
  if (activeModel && Number.isFinite(threshold)) {
    layout.shapes = [{
      type: "line", xref: "paper", x0: 0, x1: 1, y0: threshold, y1: threshold,
      line: { color: "#ff9a9f", width: 1.5, dash: "dash" },
    }];
  }
  Plotly.react("score-chart", traces, layout, { responsive: true, displaylogo: false });
}

function drawSignalChart() {
  const asset = selectedAsset();
  const timestamps = data.scenario.timeline.timestamps;
  if (!asset || !selectedSignal || !timestamps.length) {
    Plotly.purge("signal-chart");
    return;
  }
  const rows = observationSeries(asset.asset_id, selectedSignal);
  const trace = {
    x: timestamps,
    y: rows.map((row) => row?.value ?? null),
    type: "scatter",
    mode: "lines+markers",
    name: selectedSignal,
    connectgaps: false,
    line: { color: palette[0], width: 2 },
    hovertemplate: `%{x}<br>%{y}<extra>%{fullData.name}</extra>`,
  };
  const layout = commonLayout();
  const current = rows[position];
  const unit = current?.unit;
  layout.yaxis = { ...layout.yaxis, title: { text: `${selectedSignal} (${unit || t().unknownUnit})` } };
  const traces = [trace];
  if (current) {
    traces.push({
      x: [timestamps[position]], y: [current.value], type: "scatter", mode: "markers",
      name: t().selectedPoint, marker: { color: "#ffb45c", size: 10 },
      hovertemplate: "%{x}<br>%{y}<extra>%{fullData.name}</extra>",
    });
  }
  Plotly.react("signal-chart", traces, layout, { responsive: true, displaylogo: false });
}

function renderReportStatus() {
  const alerts = currentAlerts(selectedAssetId);
  $("report-status").textContent = timer
    ? t().reportPaused
    : alerts.length
      ? t().reportReady
      : t().noReport;
  $("csv").disabled = $("txt").disabled = Boolean(timer) || !alerts.length;
}

function render() {
  if (!data) return;
  renderScenarioHeader();
  renderTimeControls();
  renderValidation();
  renderAssetList();
  renderScenarioRecords();
  renderAssetDetail();
  renderSignalExplorer();
  renderDiagnostics();
  renderReportStatus();
  drawScoreChart();
  drawSignalChart();
}

function pause() {
  if (timer !== null) clearInterval(timer);
  timer = null;
}

function download(format) {
  const alerts = currentAlerts(selectedAssetId);
  if (!alerts.length || timer) return;
  const rows = alerts.map((alert) => ({
    scenario_id: data.scenario.scenario_id,
    timestamp: alert.timestamp ?? selectedTimestamp() ?? "",
    scope: alert.scope,
    asset_id: alert.asset_id ?? "",
    alert_id: alert.alert_id,
    alert_type: alert.alert_type,
    criterion: alert.criterion,
    source_result_id: alert.source_result_id ?? "",
    source_result_available: alert.source_result_unavailable
      ? "false"
      : alert.source_result_id && resultsById.has(alert.source_result_id)
        ? "true"
        : "unknown",
    source_output_type: resultsById.get(alert.source_result_id)?.output_type ?? "",
    source_output: resultsById.get(alert.source_result_id)?.output ?? "",
    source_origin: resultsById.get(alert.source_result_id)?.origin ?? "",
    source_calibration_status: resultsById.get(alert.source_result_id)?.calibration_status ?? "",
  }));
  const columns = Object.keys(rows[0]);
  const escapeCsv = (value) => `"${String(value).replaceAll('"', '""')}"`;
  const content = format === "csv"
    ? [columns.join(","), ...rows.map((row) => columns.map((key) => escapeCsv(row[key])).join(","))].join("\r\n")
    : [
      t().reportTitle,
      `${t().exportDisclaimer} ${data.scenario.scenario_name}`,
      ...rows.map((row) => columns.map((key) => `${key}: ${row[key]}`).join("\n")),
    ].join("\n\n");
  const blob = new Blob([content], {
    type: format === "csv" ? "text/csv;charset=utf-8" : "text/plain;charset=utf-8",
  });
  const url = URL.createObjectURL(blob);
  const link = document.createElement("a");
  link.href = url;
  link.download = `${data.scenario.scenario_id}-review.${format}`;
  link.click();
  setTimeout(() => URL.revokeObjectURL(url), 1000);
}

function setScenarioLoading(loading) {
  $("scenario-select").disabled = loading;
  if (loading) {
    pause();
    data = null;
    selectedAssetId = null;
    selectedSignal = null;
    activeModel = null;
    threshold = null;
    scoresByModelAndAsset = new Map();
    resultsById = new Map();
    scoreResultsByAssetModelTime = new Map();
    $("scenario-title").textContent = "Maintora";
    $("scenario-origin").textContent = "";
    $("scenario-limitations").hidden = true;
    $("validation-summary").hidden = true;
    $("active-models-status").textContent = "";
    $("active-models-list").replaceChildren();
    $("asset-list").replaceChildren();
    $("scenario-results").replaceChildren();
    $("scenario-alerts").replaceChildren();
    $("asset-summary").replaceChildren();
    $("asset-results").replaceChildren();
    $("asset-alerts").replaceChildren();
    $("signal-list").replaceChildren();
    $("signal-caption").textContent = "";
    $("score-empty").hidden = true;
    for (const id of ["signal-chart", "score-chart"]) {
      const chart = $(id);
      if (chart.classList.contains("js-plotly-plot")) Plotly.purge(chart);
    }
    $("csv").disabled = $("txt").disabled = true;
    $("error").hidden = true;
  }
}

async function loadScenario(scenarioId) {
  const request = ++scenarioRequest;
  setScenarioLoading(true);
  try {
    const loaded = await window.MaintoraApi.getScenario(scenarioId);
    if (request !== scenarioRequest) return;
    if (!loaded || !loaded.scenario || !Array.isArray(loaded.assets)) {
      throw new Error("Invalid scenario contract received from server.");
    }
    data = loaded;
    $("batch-scenario-id").value = scenarioId;
    $("batch-rul-scenario-id").value = scenarioId;
    position = 0;
    scoresByModelAndAsset = new Map();
    resultsById = new Map();
    scoreResultsByAssetModelTime = new Map();
    const timeIndex = new Map(data.scenario.timeline.timestamps.map((timestamp, index) => [timestamp, index]));
    for (const result of list(data.results)) {
      if (result.result_id) resultsById.set(result.result_id, result);
      if (result.output_type !== "score" || result.supported === false || !result.model_id) continue;
      const key = `${result.model_id}\u0000${result.asset_id}`;
      const timeKey = scoreResultKey(result.model_id, result.asset_id, result.timestamp);
      if (!scoreResultsByAssetModelTime.has(timeKey)) scoreResultsByAssetModelTime.set(timeKey, result);
      if (!scoresByModelAndAsset.has(key)) {
        scoresByModelAndAsset.set(key, Array(data.scenario.timeline.timestamps.length).fill(null));
      }
      const index = timeIndex.get(result.timestamp);
      if (index !== undefined && scoresByModelAndAsset.get(key)[index] === null) {
        scoresByModelAndAsset.get(key)[index] = result.output;
      }
    }
    selectedAssetId = data.assets[0]?.asset_id ?? null;
    selectedSignal = selectedAssetId ? availableSignals(selectedAssetId)[0] ?? null : null;
    const modelOptions = list(data.controls?.model_options);
    const availableModelIds = new Set(list(data.results)
      .filter((row) => row.output_type === "score" && row.model_id)
      .map((row) => row.model_id));
    const options = modelOptions.filter((option) => availableModelIds.has(option.model_id));
    activeModel = options.find((option) => option.model_id === data.controls?.active_model)?.model_id
      ?? options[0]?.model_id
      ?? null;
    threshold = activeModel
      ? data.controls?.thresholds_by_model?.[activeModel] ?? null
      : null;
    populateScenarioControls(options);
    $("error").hidden = true;
    render();
    refreshActiveScenarioArtifacts(scenarioId).catch((error) => {
      $("active-models-status").textContent =
        t().activeArtifactError(error.message);
    });
  } catch (error) {
    if (request !== scenarioRequest) return;
    $("error").hidden = false;
    $("error").textContent = `${t().loadError}: ${error.message}`;
    setScenarioLoading(false);
  } finally {
    if (request === scenarioRequest) $("scenario-select").disabled = false;
  }
}

function populateScenarioControls(modelOptions) {
  const selector = $("model-select");
  selector.replaceChildren(...modelOptions.map((option) => {
    const element = document.createElement("option");
    element.value = option.model_id;
    element.textContent = text(option.display_name, option.model_id);
    element.selected = option.model_id === activeModel;
    return element;
  }));
  const hasModels = modelOptions.length > 0;
  selector.disabled = !hasModels;
  const thresholds = Object.values(data.controls?.thresholds_by_model ?? {})
    .filter((value) => typeof value === "number" && Number.isFinite(value));
  const range = data.controls?.threshold_range ?? {};
  $("threshold").min = String(range.minimum ?? (thresholds.length ? Math.min(...thresholds) : 0));
  $("threshold").max = String(range.maximum ?? (thresholds.length ? Math.max(...thresholds) : 1));
  $("threshold").step = String(range.step ?? 0.001);
  $("threshold").value = String(threshold ?? $("threshold").min);
  $("threshold-value").textContent = Number.isFinite(threshold) ? threshold.toFixed(3) : "";
  $("scenario-select").disabled = false;
}

function populateScenarioList(scenarios, preferredScenarioId = null) {
  const selector = $("scenario-select");
  selector.replaceChildren(...scenarios.map((scenario) => {
    const option = document.createElement("option");
    option.value = scenario.scenario_id;
    option.textContent = text(scenario.scenario_name, scenario.scenario_id);
    return option;
  }));
  const preferred = scenarios.find((scenario) => scenario.scenario_id === preferredScenarioId)
    ?? scenarios.find((scenario) => scenario.scenario_id === "nasa-ims-2nd-test")
    ?? scenarios[0];
  if (preferred) {
    selector.value = preferred.scenario_id;
    loadScenario(preferred.scenario_id);
  }
}

function setView(view) {
  const maintenance = view === "maintenance";
  $("maintenance-view").hidden = !maintenance;
  $("data-models-view").hidden = maintenance;
  $("maintenance-navigation").hidden = !maintenance;
  document.body.dataset.view = view;
  $("maintenance-view-button").setAttribute("aria-pressed", String(maintenance));
  $("data-models-view-button").setAttribute("aria-pressed", String(!maintenance));
}

function renderCsvImportStatus() {
  if (!csvImportStatus) return;
  const status = $("csv-import-status");
  if (csvImportStatus.type === "pending") {
    status.textContent = t().importingCsv;
  } else if (csvImportStatus.type === "success") {
    status.textContent = t().csvImportSuccess(
      csvImportStatus.assets,
      csvImportStatus.observations,
      csvImportStatus.rejected,
    );
  } else {
    status.textContent = t().csvImportFailure(csvImportStatus.message);
  }
}

async function refreshScenarioList(preferredScenarioId = null) {
  const scenarios = await window.MaintoraApi.getScenarios();
  if (!Array.isArray(scenarios) || scenarios.length === 0) {
    throw new Error("No scenarios are available.");
  }
  populateScenarioList(scenarios, preferredScenarioId);
}

async function refreshModelPackages() {
  const [classification, regression] = await Promise.all([
    window.MaintoraApi.getArtifacts("", "classification"),
    window.MaintoraApi.getArtifacts("", "regression"),
  ]);
  const select = $("model-package-artifact-select");
  select.replaceChildren();
  const seen = new Set();
  for (const artifact of [...classification, ...regression]) {
    if (seen.has(artifact.artifact_id) || artifact.manifest_version !== "0.4.0") continue;
    seen.add(artifact.artifact_id);
    const option = document.createElement("option");
    option.value = artifact.artifact_id;
    option.textContent =
      `${artifact.artifact_id} (${artifact.task}/${artifact.target_type})`;
    select.append(option);
  }
  $("model-package-export").disabled = select.options.length === 0;
}

async function reimportModelPackage() {
  const file = $("model-package-file").files[0];
  if (!file) {
    $("model-package-status").textContent = "Seleziona un pacchetto ZIP.";
    return;
  }
  $("model-package-status").textContent = "Reimportazione in corso…";
  const result = await window.MaintoraApi.reimportModelPackage(file);
  $("model-package-status").textContent =
    `Reimportato come artefatto ${result.artifact_id}; disponibile ma non attivo.`;
  await refreshModelPackages();
  await refreshArtifacts();
}

async function refreshOfflineExperiments() {
  const [datasets, runs] = await Promise.all([
    window.MaintoraApi.getDatasets(),
    window.MaintoraApi.getOfflineRuns(),
  ]);
  const datasetSelect = $("offline-training-dataset-select");
  datasetSelect.replaceChildren();
  for (const dataset of datasets.filter((item) =>
    item.dataset_type === "cmapss_fd001" || item.dataset_type === "hydraulic"
  )) {
    const option = document.createElement("option");
    option.value = dataset.dataset_id;
    option.textContent =
      `${dataset.dataset_id} (${dataset.dataset_type}, ${dataset.row_count ?? "?"} righe)`;
    datasetSelect.append(option);
  }
  $("offline-training-submit").disabled = datasetSelect.options.length === 0;

  const runSelect = $("offline-run-select");
  runSelect.replaceChildren();
  for (const run of runs) {
    const option = document.createElement("option");
    option.value = run.run_id;
    option.textContent =
      `${run.run_id} (${run.case_id}/${run.task}, test=${run.test_set_status})`;
    runSelect.append(option);
  }
  $("offline-test-submit").disabled =
    runSelect.options.length === 0 ||
    runSelect.selectedOptions[0]?.textContent.includes("test=consumed");
}

async function trainOfflineExperiment() {
  const datasetId = $("offline-training-dataset-select").value;
  const scenarioId = $("offline-training-scenario-id").value.trim();
  if (!datasetId || !scenarioId) return;
  const status = $("offline-experiment-status");
  status.textContent = "Training 0.4.0 in corso…";
  try {
    const result = await window.MaintoraApi.trainOffline(datasetId, scenarioId);
    status.textContent =
      `Training completato: run ${result.run_id}, artefatto ${result.artifact_id}; ` +
      `test finale non consumato.`;
    await refreshOfflineExperiments();
    await refreshModelPackages();
  } catch (error) {
    status.textContent = `Training 0.4.0 non riuscito: ${error.message}`;
  }
}

async function evaluateOfflineTest() {
  const runId = $("offline-run-select").value;
  if (!runId) return;
  if (!window.confirm(
    "Confermi la valutazione finale sul test una sola volta? Non sarà possibile riutilizzarlo."
  )) return;
  const status = $("offline-experiment-status");
  status.textContent = "Valutazione test finale in corso…";
  try {
    const result = await window.MaintoraApi.evaluateOfflineTest(runId);
    status.textContent =
      `Test finale consumato: run ${result.run_id}, artefatto ${result.artifact_id}.`;
    await refreshOfflineExperiments();
  } catch (error) {
    status.textContent = `Valutazione test finale non riuscita: ${error.message}`;
  }
}

function renderTabularCsvImportStatus() {
  const status = $("tabular-csv-import-status");
  if (!status) return;
  if (tabularCsvImportStatus?.type === "pending") {
    status.textContent = t().importingTabularCsv;
  } else if (tabularCsvImportStatus?.type === "success") {
    status.textContent = t().tabularCsvImportSuccess(tabularCsvImportStatus.rows);
  } else if (tabularCsvImportStatus?.type === "error") {
    status.textContent = t().tabularCsvImportFailure(tabularCsvImportStatus.message);
  }
}

async function refreshOfflineCases() {
  const [cases, imports] = await Promise.all([
    window.MaintoraApi.getCases(),
    window.MaintoraApi.getOfflineImports(),
  ]);
  const select = $("offline-case-select");
  select.replaceChildren();
  for (const item of cases) {
    const option = document.createElement("option");
    option.value = item.case_id;
    option.textContent =
      `${item.case_id} (${item.task}/${item.target_type}, ` +
      `diritti=${item.rights_evidence_status})`;
    select.append(option);
  }
  const status = $("offline-cases-status");
  status.textContent = cases
    .map((item) => `${item.case_id}: ${item.rights_evidence_status}`)
    .join(" · ");
  const list = $("offline-import-status");
  list.replaceChildren();
  for (const item of imports) {
    const record = document.createElement("div");
    record.className = "record";
    const manifest = item.manifest ?? {};
    record.textContent =
      `${item.case_id} · ${item.import_status} · ${manifest.quality_status ?? "valid"} · ` +
      `${manifest.record_count ?? "?"} righe`;
    if (item.import_status === "pending") {
      const publish = document.createElement("button");
      publish.type = "button";
      publish.textContent = "Conferma pubblicazione";
      publish.addEventListener("click", async () => {
        try {
          await window.MaintoraApi.publishOfflineImport(item.import_id);
          await refreshOfflineCases();
          await refreshTabularDatasets();
          await refreshOfflineExperiments();
        } catch (error) {
          record.textContent += ` · Errore: ${error.message}`;
        }
      });
      const cancel = document.createElement("button");
      cancel.type = "button";
      cancel.textContent = "Annulla";
      cancel.addEventListener("click", async () => {
        try {
          await window.MaintoraApi.cancelOfflineImport(item.import_id);
          await refreshOfflineCases();
        } catch (error) {
          record.textContent += ` · Errore: ${error.message}`;
        }
      });
      record.append(document.createElement("br"), publish, cancel);
    }
    list.append(record);
  }
}

async function registerOfflineRights() {
  const caseId = $("offline-case-select").value;
  if (!caseId) return;
  await window.MaintoraApi.registerRightsEvidence({
    case_id: caseId,
    action: $("offline-rights-action").value,
    status: $("offline-rights-status").value,
    basis: "manual_confirmation",
    conditions: "terms_reviewed_for_the_action",
    attribution: "source",
    source: $("offline-rights-source").value.trim(),
    confirmation_reason: $("offline-rights-confirmation").value.trim(),
  });
  await refreshOfflineCases();
}

async function startOfflineImport() {
  const caseId = $("offline-case-select").value;
  if (!caseId) return;
  const result = await window.MaintoraApi.startOfflineImport(caseId);
  $("offline-cases-status").textContent =
    `Import in attesa di pubblicazione: ${result.import_id}`;
  await refreshOfflineCases();
}

async function refreshTabularDatasets() {
  const datasets = await window.MaintoraApi.getDatasets();
  const select = $("training-dataset-select");
  select.replaceChildren();
  for (const dataset of datasets.filter((item) => item.dataset_type === "tabular_training")) {
    const option = document.createElement("option");
    option.value = dataset.dataset_id;
    option.textContent = `${dataset.dataset_id} (${dataset.row_count ?? "?"} rows)`;
    select.append(option);
  }
  $("train-tabular-button").disabled = select.options.length === 0;
}

async function refreshArtifacts() {
  const scenarioId = $("activation-scenario-id").value.trim();
  const [classificationArtifacts, regressionArtifacts, activeCatalog] =
    await Promise.all([
      window.MaintoraApi.getArtifacts(scenarioId, "classification"),
      window.MaintoraApi.getArtifacts(scenarioId, "regression"),
      window.MaintoraApi.getActiveArtifacts(),
    ]);
  activeArtifactCatalog = activeCatalog;
  const artifactsById = new Map();
  for (const [task, entries] of [
    ["classification", classificationArtifacts],
    ["regression", regressionArtifacts],
  ]) {
    for (const artifact of entries) {
      if (artifact.task && artifact.task !== task) continue;
      artifactsById.set(artifact.artifact_id, artifact);
    }
  }
  const artifacts = [...artifactsById.values()];
  artifactCatalogEntries = artifacts;
  const select = $("activation-artifact-select");
  select.replaceChildren();
  const list = $("artifact-list");
  list.replaceChildren();
  for (const artifact of artifacts) {
    const task = artifact.task || "classification";
    const targetType = artifact.target_type ||
      (task === "classification" ? "binary_classification" : "continuous_generic");
    const option = document.createElement("option");
    option.value = artifact.artifact_id;
    option.dataset.targetType = targetType;
    option.dataset.task = task;
    const activeReference = getActiveArtifactReference(scenarioId, task, targetType);
    const isActive = activeReference?.artifact_id === artifact.artifact_id;
    option.textContent =
      `${artifact.artifact_id} (${task}/${targetType})` +
      `${isActive ? ` — ${t().activeArtifact}` : ""}` +
      `${artifact.compatible ? "" : " (non compatibile)"}`;
    option.disabled = !artifact.compatible;
    select.append(option);
    const record = document.createElement("p");
    record.textContent = artifact.compatible
      ? `${task}/${targetType} — ${describeArtifactForChange(artifact.artifact_id, artifact)}` +
        `${isActive ? ` — ${t().activeArtifact}` : ""}`
      : `${artifact.artifact_id}: non utilizzabile - ${artifact.reason}`;
    list.append(record);
  }
  $("activate-artifact-button").disabled =
    !Array.from(select.options).some((option) => !option.disabled);
  updateRollbackButton();
}

function describeArtifactForChange(artifactId, artifact) {
  if (!artifact) return artifactId;
  const details = [
    artifact.model,
    `labels=${artifact.label_nature}`,
    `validation=${artifact.validation_status}`,
    typeof artifact.model_sha256 === "string"
      ? `${t().checksum} ${artifact.model_sha256}`
      : null,
  ];
  const validationMetrics = artifact.metrics?.validation;
  if (validationMetrics && typeof validationMetrics === "object") {
    const metricSummary = Object.entries(validationMetrics)
      .filter(([, value]) => typeof value === "number" && Number.isFinite(value))
      .map(([name, value]) => `${name}=${value.toFixed(3)}`)
      .join(", ");
    if (metricSummary) {
      details.push(`${t().validationMetrics}: ${metricSummary}`);
    }
  }
  if (artifact.target_unit) {
    details.push(`${t().targetUnit}: ${artifact.target_unit}`);
  }
  const horizon = artifact.horizon_definition;
  if (horizon && typeof horizon === "object") {
    details.push(
      `${t().horizon}: ${horizon.horizon} ${horizon.unit} · ${horizon.event}`,
    );
  }
  if (artifact.rul_cap !== null && artifact.rul_cap !== undefined) {
    details.push(`${t().rulCap}: ${artifact.rul_cap}`);
  }
  return `${artifactId} (${details.filter(Boolean).join("; ")})`;
}

async function refreshActiveScenarioArtifacts(scenarioId) {
  const listElement = $("active-models-list");
  const status = $("active-models-status");
  listElement.replaceChildren();
  const catalog = await window.MaintoraApi.getActiveArtifacts();
  activeArtifactCatalog = catalog;
  const references = Object.values(catalog.active ?? {}).filter(
    (reference) => reference.scenario_id === scenarioId,
  );
  if (references.length === 0) {
    status.textContent = t().noActiveModel;
    return;
  }
  const artifactsByTask = new Map(
    await Promise.all(
      [...new Set(references.map((reference) => reference.task))].map(
        async (task) => [
          task,
          await window.MaintoraApi.getArtifacts(scenarioId, task),
        ],
      ),
    ),
  );
  for (const reference of references) {
    const artifact = (artifactsByTask.get(reference.task) ?? []).find(
      (item) => item.artifact_id === reference.artifact_id,
    );
    const card = document.createElement("article");
    card.className = "record";
    const heading = document.createElement("strong");
    heading.textContent =
      `${reference.task} / ${reference.target_type} — ` +
      `${artifact?.model ?? reference.artifact_id}`;
    card.append(heading);
    if (!artifact || !artifact.compatible) {
      const error = document.createElement("span");
      error.className = "status-badge status-badge-error";
      error.textContent =
        artifact?.reason ?? t().activeManifestUnavailable;
      card.append(error);
      listElement.append(card);
      continue;
    }
    for (const badgeText of artifactStatusBadges(artifact, reference)) {
      const badge = document.createElement("span");
      badge.className = "status-badge";
      badge.textContent = badgeText;
      card.append(badge);
    }
    const details = document.createElement("span");
    const horizon = artifact.horizon_definition;
    const horizonText =
      horizon && typeof horizon === "object"
        ? ` · ${horizon.horizon} ${horizon.unit} · ${horizon.event}`
        : "";
    details.textContent =
      `${t().artifactPrefix} ${reference.artifact_id} · ${artifact.validation_status}` +
      `${artifact.target_unit ? ` · ${artifact.target_unit}` : ""}${horizonText}`;
    card.append(details);
    const manifestDetails = document.createElement("details");
    const manifestSummary = document.createElement("summary");
    manifestSummary.textContent = t().manifestDetails;
    manifestDetails.append(manifestSummary);
    const manifestLimits = {
      rul_derivation: artifact.rul_derivation,
      rul_cap: artifact.rul_cap,
      rul_tolerance: artifact.rul_tolerance,
      rul_counts: artifact.rul_counts,
      censored_policy: artifact.censored_policy,
      negative_rul_policy: artifact.negative_rul_policy,
    };
    const manifestEntries = [
      [t().scenario, artifact.scenario_id],
      ["task / target_type", `${artifact.task} / ${artifact.target_type}`],
      [t().manifestVersion, artifact.manifest_version],
      [t().modelVersion, artifact.engine_version],
      [
        t().serializerVersion,
        `${artifact.serialization_format ?? "—"} / ${artifact.serializer_version ?? "—"}`,
      ],
      [t().features, artifact.feature_columns],
      [
        t().targetColumn,
        artifact.target_unit
          ? `${artifact.target_column} (${artifact.target_unit})`
          : artifact.target_column,
      ],
      [t().horizon, artifact.horizon_definition],
      [t().labelNature, artifact.label_nature],
      [t().split, artifact.split],
      [t().metrics, artifact.metrics],
      [t().horizonBins, artifact.rul_horizon_bins],
      [t().horizonCoverage, artifact.rul_horizon_coverage],
      [t().limits, manifestLimits],
      [t().checksum, artifact.model_sha256],
    ];
    for (const [label, value] of manifestEntries) {
      const line = document.createElement("p");
      line.className = "muted";
      const displayValue =
        value === undefined || value === null
          ? "—"
          : typeof value === "object"
            ? JSON.stringify(value, null, 2)
            : value;
      line.textContent = `${label}: ${displayValue}`;
      manifestDetails.append(line);
    }
    card.append(manifestDetails);
    if (artifact.label_nature === "synthetic") {
      const disclaimer = document.createElement("span");
      disclaimer.className = "status-badge status-badge-warning";
      disclaimer.textContent = t().syntheticDisclaimer;
      card.append(disclaimer);
    }
    listElement.append(card);
  }
  status.textContent = "";
}

function artifactStatusBadges(artifact, reference) {
  const badges = [];
  if (reference.task === "regression" && reference.target_type === "rul") {
    const horizon = artifact.horizon_definition;
    const tolerance = artifact.rul_tolerance;
    const complete =
      typeof artifact.time_unit === "string" &&
      typeof artifact.target_unit === "string" &&
      horizon &&
      typeof horizon === "object" &&
      ["horizon", "unit", "event"].every(
        (key) => typeof horizon[key] === "string" && horizon[key],
      ) &&
      tolerance &&
      typeof tolerance === "object" &&
      ["absolute", "relative"].includes(tolerance.type) &&
      typeof artifact.rul_derivation === "string";
    if (!complete) badges.push(t().badgeRulUnavailable);
    else if (artifact.rul_derivation === "provided") badges.push(t().badgeRulProvided);
    else if (
      ["independent_test", "observed_validation"].includes(artifact.validation_status)
    ) {
      badges.push(t().badgeRulIndependent);
    } else badges.push(t().badgeRulUnvalidated);
  } else if (reference.target_type === "continuous_generic") {
    badges.push(t().badgeNumeric);
  } else if (artifact.validation_status) {
    badges.push(String(artifact.validation_status));
  }
  if (artifact.label_nature === "synthetic") badges.push(t().badgeSynthetic);
  if (artifact.label_nature === "proxy") badges.push(t().badgeProxy);
  return badges;
}

function getActiveArtifactReference(scenarioId, task, targetType) {
  const active = activeArtifactCatalog.active ?? {};
  return active[`${scenarioId}/${task}/${targetType}`] ??
    (task === "classification" && targetType === "binary_classification"
      ? active[`${scenarioId}/${task}`]
      : null);
}

function updateRollbackButton() {
  const selected = $("activation-artifact-select").selectedOptions[0];
  if (!selected) {
    $("rollback-artifact-button").disabled = true;
    return;
  }
  const reference = getActiveArtifactReference(
    $("activation-scenario-id").value.trim(),
    selected.dataset.task,
    selected.dataset.targetType,
  );
  $("rollback-artifact-button").disabled = !reference?.artifact_id;
}

async function trainTabularModel() {
  const datasetId = $("training-dataset-select").value;
  const scenarioId = $("training-scenario-id").value.trim();
  if (!datasetId || !scenarioId) return;
  $("training-status").textContent = "Training in corso…";
  try {
    const result = await window.MaintoraApi.trainTabular(
      datasetId,
      scenarioId,
    );
    $("training-status").textContent =
      `Training completato: artefatto ${result.artifact_id}; run ${result.run_id}; ` +
      `test accuracy=${result.metrics.test.accuracy.toFixed(3)}, F1=${result.metrics.test.f1.toFixed(3)}`;
    $("activation-scenario-id").value = scenarioId;
    await refreshArtifacts();
  } catch (error) {
    $("training-status").textContent = `Training non riuscito: ${error.message}`;
  }
}

async function activateTabularArtifact() {
  const artifactId = $("activation-artifact-select").value;
  const selectedArtifact = $("activation-artifact-select").selectedOptions[0];
  const targetType =
    selectedArtifact?.dataset.targetType || "binary_classification";
  const task = selectedArtifact?.dataset.task || "classification";
  const scenarioId = $("activation-scenario-id").value.trim();
  const reason = $("activation-reason").value.trim();
  if (!artifactId || !scenarioId || !reason) {
    $("activation-status").textContent = "Artefatto, scenario e motivo sono obbligatori.";
    return;
  }
  const activeReference = getActiveArtifactReference(
    scenarioId,
    task,
    targetType,
  );
  const previousArtifact = artifactCatalogEntries.find(
    (artifact) => artifact.artifact_id === activeReference?.artifact_id,
  );
  const nextArtifact = artifactCatalogEntries.find(
    (artifact) => artifact.artifact_id === artifactId,
  );
  if (!window.confirm(t().confirmActivation(
    scenarioId,
    task,
    targetType,
    activeReference
      ? describeArtifactForChange(activeReference.artifact_id, previousArtifact)
      : t().noActiveModel,
    describeArtifactForChange(artifactId, nextArtifact),
    reason,
  ))) return;
  try {
    const result = await window.MaintoraApi.activateArtifact(
      artifactId,
      scenarioId,
      task,
      targetType,
      reason,
    );
    $("activation-status").textContent =
      `Artefatto attivo: ${result.artifact_id} per ` +
      `${result.scenario_id}/${task}/${targetType}.`;
    await refreshArtifacts();
  } catch (error) {
    $("activation-status").textContent = `Attivazione non riuscita: ${error.message}`;
  }
}

async function rollbackArtifact() {
  const selected = $("activation-artifact-select").selectedOptions[0];
  const scenarioId = $("activation-scenario-id").value.trim();
  const task = selected?.dataset.task;
  const targetType = selected?.dataset.targetType;
  const reason = $("activation-reason").value.trim();
  if (!selected || !scenarioId || !reason) {
    $("activation-status").textContent =
      "Seleziona un ambito attivo e inserisci il motivo del rollback.";
    return;
  }
  const activeReference = getActiveArtifactReference(
    scenarioId,
    task,
    targetType,
  );
  if (!activeReference?.artifact_id) {
    $("activation-status").textContent =
      "Nessun artefatto attivo disponibile per il rollback.";
    return;
  }
  const activeArtifact = artifactCatalogEntries.find(
    (artifact) => artifact.artifact_id === activeReference.artifact_id,
  );
  if (!window.confirm(t().confirmRollback(
    scenarioId,
    task,
    targetType,
    describeArtifactForChange(activeReference.artifact_id, activeArtifact),
    reason,
  ))) return;
  try {
    const result = await window.MaintoraApi.rollbackArtifact(
      scenarioId,
      task,
      targetType,
      reason,
    );
    $("activation-status").textContent =
      `Rollback completato: ${result.artifact_id} per ` +
      `${result.scenario_id}/${result.task}/${result.target_type}.`;
    await refreshArtifacts();
  } catch (error) {
    $("activation-status").textContent = `Rollback non riuscito: ${error.message}`;
  }
}

function renderBatchPreview(previewRows, rowCount, containerId) {
  const container = $(containerId);
  container.replaceChildren();
  const note = document.createElement("p");
  note.className = "muted";
  note.textContent = t().batchPreviewNote(previewRows.length, rowCount);
  container.append(note);
  const disclaimer = document.createElement("p");
  disclaimer.className = "status-badge status-badge-warning";
  disclaimer.textContent = t().batchTargetUnavailable;
  container.append(disclaimer);
  for (const row of previewRows) {
    appendRecord(container, t().batchRow(row.source_row), [
      [t().batchValue, row.predicted_value],
      [t().batchUnit, row.target_unit || "—"],
      [t().batchStatus, row.validation_status],
      [t().batchModel, row.model],
      [t().batchArtifact, row.artifact_id],
    ]);
  }
}

function renderBatchResult(result, scenarioId, statusId, previewId, downloadId) {
  const manifest = result.manifest;
  $(statusId).textContent = t().batchSuccess(
    result.row_count,
    scenarioId,
    manifest.task,
    manifest.model,
    manifest.target_unit ?? "—",
    manifest.validation_status,
    result.artifact_id,
  );
  renderBatchPreview(result.preview_rows, result.row_count, previewId);
  const download = $(downloadId);
  download.hidden = false;
  download.textContent = t().downloadBatchResults;
  download.href =
    `/api/batch-results/${encodeURIComponent(result.artifact_id)}/${encodeURIComponent(result.batch_id)}.csv`;
}

async function runTabularBatchInference() {
  const file = $("batch-csv-file").files[0];
  const scenarioId = $("batch-scenario-id").value.trim();
  if (!file || !scenarioId) {
    $("batch-status").textContent = t().batchMissingInput;
    return;
  }
  $("batch-status").textContent = t().batchRunning;
  $("batch-preview").replaceChildren();
  try {
    const result = await window.MaintoraApi.runBatchInference(
      file,
      scenarioId,
      "classification",
      "binary_classification",
    );
    renderBatchResult(
      result,
      scenarioId,
      "batch-status",
      "batch-preview",
      "batch-download",
    );
  } catch (error) {
    $("batch-status").textContent = t().batchFailure(error.message);
  }
}

async function runRulBatchInference() {
  const file = $("batch-rul-csv-file").files[0];
  const scenarioId = $("batch-rul-scenario-id").value.trim();
  if (!file || !scenarioId) {
    $("batch-rul-status").textContent = t().batchMissingInput;
    return;
  }
  $("batch-rul-status").textContent = t().batchRunning;
  $("batch-rul-preview").replaceChildren();
  try {
    const result = await window.MaintoraApi.runBatchInference(
      file,
      scenarioId,
      "regression",
      "rul",
    );
    renderBatchResult(
      result,
      scenarioId,
      "batch-rul-status",
      "batch-rul-preview",
      "batch-rul-download",
    );
  } catch (error) {
    $("batch-rul-status").textContent = t().batchFailure(error.message);
  }
}

async function refreshRulDatasets() {
  const datasets = await window.MaintoraApi.getDatasets();
  const select = $("rul-dataset-select");
  select.replaceChildren();
  for (const dataset of datasets.filter((item) =>
    item.dataset_type === "tabular_training"
  )) {
    const option = document.createElement("option");
    option.value = dataset.dataset_id;
    option.textContent = `${dataset.dataset_id} (${dataset.row_count ?? "?"} rows)`;
    select.append(option);
  }
  $("rul-training-button").disabled = select.options.length === 0;
}

async function submitRulProfile(event) {
  event.preventEvent?.();
  event.preventDefault();
  const file = $("rul-csv-file").files[0];
  if (!file) return;
  const derivation = $("rul-derivation").value;
  const binsText = $("rul-horizon-bins").value.trim();
  let rulHorizonBins = [];
  if (binsText) {
    try {
      rulHorizonBins = JSON.parse(binsText);
      if (!Array.isArray(rulHorizonBins)) throw new Error("not an array");
    } catch {
      $("rul-profile-status").textContent = t().rulHorizonBinsJsonError;
      return;
    }
  }
  const profile = {
    profile_version: "0.3.0",
    task: "regression",
    target_type: "rul",
    feature_columns: $("rul-feature-columns").value
      .split(",")
      .map((item) => item.trim())
      .filter(Boolean),
    target_column: $("rul-target-column").value.trim(),
    group_column: $("rul-group-column").value.trim(),
    time_column: $("rul-time-column").value.trim(),
    event_time_column: $("rul-event-time-column").value.trim() || null,
    excluded_columns: [],
    missing_values: "reject",
    label_nature: $("rul-label-nature").value,
    horizon: {
      unit: $("rul-horizon-unit").value,
      event: $("rul-horizon-event").value.trim(),
    },
    rul_derivation: derivation,
    rul_tolerance: {
      type: "absolute",
      value: Number($("rul-tolerance").value),
      unit: $("rul-horizon-unit").value,
    },
    censored_policy: $("rul-censored-policy").value,
    negative_rul_policy: $("rul-negative-policy").value,
    rul_cap: $("rul-cap").value === ""
      ? null
      : Number($("rul-cap").value),
    rul_horizon_bins: rulHorizonBins,
    split: {
      strategy: "grouped_by_asset",
      seed: Number($("rul-split-seed").value),
      train_fraction: 0.6,
      validation_fraction: 0.2,
      test_fraction: 0.2,
    },
  };
  const headers = {
    "Content-Type": "text/csv; charset=utf-8",
    "X-Source-Filename": encodeURIComponent(file.name),
  };
  try {
    $("rul-profile-status").textContent = "Validazione profilo RUL in corso…";
    const result = await window.MaintoraApi.importTabularCsv(
      file,
      profile,
      headers,
    );
    $("rul-profile-status").textContent =
      `Profilo RUL importato: ${result.row_count} righe salvate nel workspace.`;
    await refreshRulDatasets();
  } catch (error) {
    $("rul-profile-status").textContent =
      `Import RUL non riuscito: ${error.message}`;
  }
}

async function trainRulModel() {
  const datasetId = $("rul-dataset-select").value;
  const scenarioId = $("rul-training-scenario").value.trim();
  const modelName = $("rul-model-select").value;
  if (!datasetId || !scenarioId) return;
  try {
    $("rul-training-status").textContent = "Training RUL in corso…";
    const result = await window.MaintoraApi.trainRegression(
      datasetId,
      scenarioId,
      modelName,
    );
    $("rul-training-status").textContent =
      `Training RUL completato: artefatto ${result.artifact_id}; ` +
      `MAE validation=${result.metrics.validation.mae.toFixed(3)}, ` +
      `RMSE validation=${result.metrics.validation.rmse.toFixed(3)}.`;
    $("activation-scenario-id").value = scenarioId;
    $("batch-rul-scenario-id").value = scenarioId;
    await refreshArtifacts();
    await refreshRegressionRuns(result.run_id);
  } catch (error) {
    $("rul-training-status").textContent =
      `Training RUL non riuscito: ${error.message}`;
  }
}

async function refreshRegressionRuns(preferredRunId = null) {
  const runs = await window.MaintoraApi.getRegressionRuns();
  const select = $("regression-run-select");
  select.replaceChildren();
  for (const run of runs) {
    const option = document.createElement("option");
    option.value = run.run_id;
    option.dataset.testSetStatus = run.test_set_status;
    option.textContent =
      `${run.scenario_id} / ${run.target_type} / ${run.model} — ` +
      `${run.test_set_status === "consumed" ? t().regressionTestConsumed : t().regressionTestPending}`;
    select.append(option);
  }
  if (preferredRunId) select.value = preferredRunId;
  $("evaluate-regression-test-button").disabled =
    select.options.length === 0 ||
    select.selectedOptions[0]?.dataset.testSetStatus !== "not_consumed";
}

async function evaluateRegressionTest() {
  const runId = $("regression-run-select").value;
  if (!runId || !window.confirm(t().confirmRegressionTest)) return;
  const button = $("evaluate-regression-test-button");
  button.disabled = true;
  $("regression-test-status").textContent = "Valutazione finale sul test in corso…";
  let result;
  try {
    result = await window.MaintoraApi.evaluateRegressionTest(runId, true);
  } catch (error) {
    $("regression-test-status").textContent =
      `Valutazione finale non riuscita: ${error.message}`;
    try {
      await refreshRegressionRuns(runId);
    } catch (refreshError) {
      $("regression-test-status").textContent +=
        ` Aggiornamento elenco non riuscito: ${refreshError.message}`;
    }
    return;
  }
  const testMetrics = result.metrics.test;
  $("regression-test-status").textContent =
    `Test valutato una sola volta: MAE=${testMetrics.mae.toFixed(3)}, ` +
    `RMSE=${testMetrics.rmse.toFixed(3)}; artefatto ${result.artifact_id}.`;
  try {
    await refreshRegressionRuns(runId);
  } catch (error) {
    $("regression-test-status").textContent +=
      ` Aggiornamento elenco non riuscito: ${error.message}`;
  }
}

async function submitTabularCsvImport(event) {
  event.preventDefault();
  const file = $("tabular-csv-file").files[0];
  if (!file) return;
  const commaSeparated = (value) =>
    value.split(",").map((item) => item.trim()).filter(Boolean);
  let classMapping;
  try {
    classMapping = JSON.parse($("tabular-class-mapping").value);
  } catch (error) {
    tabularCsvImportStatus = { type: "error", message: "class_mapping must be valid JSON" };
    renderTabularCsvImportStatus();
    return;
  }
  const profile = {
    profile_version: "0.2.0",
    task: "classification",
    feature_columns: commaSeparated($("tabular-feature-columns").value),
    target_column: $("tabular-target-column").value.trim(),
    class_mapping: classMapping,
    group_column: $("tabular-group-column").value.trim() || null,
    time_column: $("tabular-time-column").value.trim() || null,
    excluded_columns: commaSeparated($("tabular-excluded-columns").value),
    missing_values: "reject",
    label_nature: $("tabular-label-nature").value,
    split: {
      strategy: $("tabular-split-strategy").value,
      seed: Number($("tabular-split-seed").value),
      train_fraction: Number($("tabular-train-fraction").value),
      validation_fraction: Number($("tabular-validation-fraction").value),
      test_fraction: Number($("tabular-test-fraction").value),
    },
  };
  const headers = {
    "Content-Type": "text/csv; charset=utf-8",
    "X-Source-Filename": encodeURIComponent(file.name),
  };
  const button = $("tabular-csv-import-submit");
  button.disabled = true;
  tabularCsvImportStatus = { type: "pending" };
  renderTabularCsvImportStatus();
  try {
    const result = await window.MaintoraApi.importTabularCsv(
      file,
      profile,
      headers,
    );
    tabularCsvImportStatus = { type: "success", rows: result.row_count };
    renderTabularCsvImportStatus();
    await refreshTabularDatasets();
  } catch (error) {
    tabularCsvImportStatus = { type: "error", message: error.message };
    renderTabularCsvImportStatus();
  } finally {
    button.disabled = false;
  }
}

async function submitCsvImport(event) {
  event.preventDefault();
  const file = $("csv-file").files[0];
  if (!file) return;

  const mapping = {
    asset_id: $("map-asset-id").value.trim(),
    timestamp: $("map-timestamp").value.trim(),
    signal_name: $("map-signal-name").value.trim(),
    value: $("map-value").value.trim(),
  };
  for (const [field, id] of [
    ["sensor_id", "map-sensor-id"],
    ["observation_id", "map-observation-id"],
    ["unit", "map-unit"],
    ["quality_status", "map-quality"],
  ]) {
    const column = $(id).value.trim();
    if (column) mapping[field] = column;
  }
  const scenario = {
    scenario_id: $("import-scenario-id").value.trim(),
    scenario_type: $("import-scenario-type").value,
  };
  for (const [field, id] of [
    ["scenario_name", "import-scenario-name"],
    ["scenario_origin", "import-scenario-origin"],
  ]) {
    const value = $(id).value.trim();
    if (value) scenario[field] = value;
  }
  const timezoneConvention = $("timezone-convention").value.trim();
  const headers = {
    "Content-Type": "text/csv; charset=utf-8",
    "X-Source-Filename": encodeURIComponent(file.name),
    "X-Column-Mapping": encodeURIComponent(JSON.stringify(mapping)),
    "X-Scenario-Metadata": encodeURIComponent(JSON.stringify(scenario)),
  };
  if (timezoneConvention) {
    headers["X-Timezone-Convention"] = encodeURIComponent(timezoneConvention);
  }

  const button = $("csv-import-submit");
  button.disabled = true;
  csvImportStatus = { type: "pending" };
  renderCsvImportStatus();
  try {
    const result = await window.MaintoraApi.importTemporalCsv(file, headers);
    csvImportStatus = {
      type: "success",
      assets: result.asset_count,
      observations: result.observation_count,
      rejected: result.rejected_count,
    };
    renderCsvImportStatus();
    await refreshScenarioList(result.scenario_id);
    setView("maintenance");
  } catch (error) {
    csvImportStatus = { type: "error", message: error.message };
    renderCsvImportStatus();
  } finally {
    button.disabled = false;
  }
}

$("maintenance-view-button").addEventListener("click", () => {
  setView("maintenance");
  refreshActiveScenarioArtifacts($("scenario-select").value).catch((error) => {
    $("active-models-status").textContent =
      t().activeArtifactError(error.message);
  });
});
$("data-models-view-button").addEventListener("click", () => setView("data-models"));
$("offline-rights-submit").addEventListener("click", () => {
  registerOfflineRights().catch((error) => {
    $("offline-cases-status").textContent = `Errore diritti: ${error.message}`;
  });
});
$("offline-import-start").addEventListener("click", () => {
  startOfflineImport().catch((error) => {
    $("offline-cases-status").textContent = `Importazione non avviata: ${error.message}`;
  });
});
$("offline-training-submit").addEventListener("click", () => {
  trainOfflineExperiment().catch((error) => {
    $("offline-experiment-status").textContent = `Training non riuscito: ${error.message}`;
  });
});
$("offline-test-submit").addEventListener("click", () => {
  evaluateOfflineTest().catch((error) => {
    $("offline-experiment-status").textContent = `Valutazione non riuscita: ${error.message}`;
  });
});
$("model-package-export").addEventListener("click", () => {
  const artifactId = $("model-package-artifact-select").value;
  if (!artifactId) return;
  $("model-package-status").textContent = "Preparazione pacchetto modello…";
  window.open(`/api/model-packages/${encodeURIComponent(artifactId)}.zip`, "_blank");
});
$("model-package-reimport").addEventListener("click", () => {
  reimportModelPackage().catch((error) => {
    $("model-package-status").textContent = `Reimportazione non riuscita: ${error.message}`;
  });
});
$("report-json-export").addEventListener("click", () => {
  const runId = $("offline-run-select").value;
  if (!runId) return;
  window.open(window.MaintoraApi.exportReleaseReport(runId, "json"), "_blank");
});
$("report-html-export").addEventListener("click", () => {
  const runId = $("offline-run-select").value;
  if (!runId) return;
  window.open(window.MaintoraApi.exportReleaseReport(runId, "html"), "_blank");
});
$("csv-import-form").addEventListener("submit", submitCsvImport);
$("tabular-csv-import-form").addEventListener("submit", submitTabularCsvImport);
$("rul-profile-form").addEventListener("submit", submitRulProfile);
$("train-tabular-button").addEventListener("click", trainTabularModel);
$("rul-training-button").addEventListener("click", trainRulModel);
$("evaluate-regression-test-button").addEventListener("click", evaluateRegressionTest);
$("regression-run-select").addEventListener("change", () => {
  $("evaluate-regression-test-button").disabled =
    $("regression-run-select").selectedOptions[0]?.dataset.testSetStatus !== "not_consumed";
});
$("activate-artifact-button").addEventListener("click", activateTabularArtifact);
$("rollback-artifact-button").addEventListener("click", rollbackArtifact);
$("activation-artifact-select").addEventListener("change", updateRollbackButton);
$("batch-inference-button").addEventListener("click", runTabularBatchInference);
$("batch-rul-inference-button").addEventListener("click", runRulBatchInference);
$("activation-scenario-id").addEventListener("change", () => {
  refreshArtifacts().catch((error) => {
    $("activation-status").textContent = `Impossibile aggiornare gli artefatti: ${error.message}`;
  });
});
$("language").addEventListener("change", () => {
  setLanguage();
  refreshActiveScenarioArtifacts($("scenario-select").value).catch((error) => {
    $("active-models-status").textContent =
      t().activeArtifactError(error.message);
  });
  refreshArtifacts().catch((error) => {
    $("activation-status").textContent =
      `Impossibile aggiornare gli artefatti: ${error.message}`;
  });
  refreshRegressionRuns().catch((error) => {
    $("regression-test-status").textContent =
      `Impossibile aggiornare gli esperimenti: ${error.message}`;
  });
});
$("scenario-select").addEventListener("change", (event) => loadScenario(event.target.value));
$("asset-search").addEventListener("input", renderAssetList);
$("signal-search").addEventListener("input", () => {
  renderSignalExplorer();
  drawSignalChart();
});
$("model-select").addEventListener("change", (event) => {
  activeModel = event.target.value;
  threshold = data.controls.thresholds_by_model[activeModel] ?? null;
  $("threshold").value = String(threshold ?? $("threshold").min);
  render();
});
$("threshold").addEventListener("input", (event) => {
  threshold = Number(event.target.value);
  $("threshold-value").textContent = threshold.toFixed(3);
  render();
});
$("position").addEventListener("input", (event) => {
  pause();
  position = Number(event.target.value) - 1;
  render();
});
$("play").addEventListener("click", () => {
  if (!data) return;
  if (timer !== null) pause();
  else {
    const lastPosition = data.scenario.timeline.timestamps.length - 1;
    if (position >= lastPosition) position = 0;
    timer = setInterval(() => {
      position += 1;
      if (position >= data.scenario.timeline.timestamps.length - 1) {
        position = lastPosition;
        pause();
      }
      render();
    }, 100);
  }
  render();
});
$("technical-view").addEventListener("toggle", () => {
  if ($("technical-view").open && data) renderDiagnostics();
});
$("csv").addEventListener("click", () => download("csv"));
$("txt").addEventListener("click", () => download("txt"));

window.MaintoraApi.getConfig()
  .then((config) => {
    workspaceRootText = config.workspace_root;
    $("workspace-path").textContent = t().workspacePath(workspaceRootText);
  })
  .catch((error) => {
    $("workspace-path").textContent = t().csvImportFailure(error.message);
  });

refreshScenarioList()
  .catch((error) => {
    $("error").hidden = false;
    $("error").textContent = `${t().loadError}: ${error.message}`;
  });
refreshTabularDatasets().catch((error) => {
  $("training-status").textContent = `Impossibile caricare i dataset: ${error.message}`;
});
refreshOfflineCases().catch((error) => {
  $("offline-cases-status").textContent = `Impossibile caricare il catalogo: ${error.message}`;
});
refreshOfflineExperiments().catch((error) => {
  $("offline-experiment-status").textContent = `Impossibile caricare gli esperimenti: ${error.message}`;
});
refreshModelPackages().catch((error) => {
  $("model-package-status").textContent = `Impossibile caricare i pacchetti modello: ${error.message}`;
});
refreshRulDatasets().catch((error) => {
  $("rul-profile-status").textContent =
    `Impossibile aggiornare i dataset RUL: ${error.message}`;
});
refreshRegressionRuns().catch((error) => {
  $("regression-test-status").textContent =
    `Impossibile aggiornare gli esperimenti: ${error.message}`;
});
refreshArtifacts().catch((error) => {
  $("activation-status").textContent = `Impossibile caricare gli artefatti: ${error.message}`;
});
