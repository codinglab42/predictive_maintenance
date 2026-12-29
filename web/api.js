"use strict";

window.MaintoraApi = (() => {
  async function requestJson(path, options = {}) {
    const response = await fetch(path, options);
    const result = await response.json();
    if (!response.ok) {
      throw new Error(result.error ?? `HTTP ${response.status}`);
    }
    return result;
  }

  return {
    getJson: (path) => requestJson(path),
    getScenarios: () => requestJson("/api/scenarios"),
    getScenario: (scenarioId) =>
      requestJson(`/api/scenario/${encodeURIComponent(scenarioId)}`),
    getDatasets: () => requestJson("/api/datasets"),
    getCases: () => requestJson("/api/cases"),
    getOfflineImports: () => requestJson("/api/offline-imports"),
    getOfflineRuns: () => requestJson("/api/offline-runs"),
    getRights: () => requestJson("/api/rights"),
    registerRightsEvidence: (document) =>
      requestJson("/api/rights/evidence", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify(document),
      }),
    startOfflineImport: (caseId) =>
      requestJson("/api/import/offline/start", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ case_id: caseId }),
      }),
    publishOfflineImport: (importId) =>
      requestJson("/api/import/offline/publish", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ import_id: importId, confirm: true }),
      }),
    cancelOfflineImport: (importId) =>
      requestJson("/api/import/offline/cancel", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ import_id: importId }),
      }),
    trainOffline: (datasetId, scenarioId) =>
      requestJson("/api/train/offline", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: datasetId,
          scenario_id: scenarioId,
        }),
      }),
    evaluateOfflineTest: (runId) =>
      requestJson("/api/evaluate/offline-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, confirm: true }),
      }),
    reimportModelPackage: (file) =>
      requestJson("/api/models/reimport", {
        method: "POST",
        headers: { "Content-Type": "application/zip" },
        body: file,
      }),
    exportReleaseReport: (runId, format) =>
      `/api/reports/${encodeURIComponent(runId)}.${format}`,
    getArtifacts: (scenarioId, task) =>
      requestJson(
        `/api/artifacts?scenario_id=${encodeURIComponent(scenarioId)}&task=${encodeURIComponent(task)}`,
      ),
    getActiveArtifacts: () => requestJson("/api/active-artifacts"),
    getRegressionRuns: () => requestJson("/api/regression-runs"),
    getConfig: () => requestJson("/api/config"),
    trainTabular: (datasetId, scenarioId) =>
      requestJson("/api/train/tabular", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: datasetId,
          scenario_id: scenarioId,
        }),
      }),
    trainRegression: (datasetId, scenarioId, modelName) =>
      requestJson("/api/train/regression", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          dataset_id: datasetId,
          scenario_id: scenarioId,
          model_name: modelName,
        }),
      }),
    evaluateRegressionTest: (runId, confirmed) =>
      requestJson("/api/evaluate/regression-test", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ run_id: runId, confirm: confirmed }),
      }),
    activateArtifact: (artifactId, scenarioId, task, targetType, reason) =>
      requestJson("/api/artifacts/activate", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          artifact_id: artifactId,
          scenario_id: scenarioId,
          task,
          target_type: targetType,
          reason,
        }),
      }),
    rollbackArtifact: (scenarioId, task, targetType, reason) =>
      requestJson("/api/artifacts/rollback", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          scenario_id: scenarioId,
          task,
          target_type: targetType,
          reason,
        }),
      }),
    importTabularCsv: (file, profile, headers) =>
      requestJson("/api/import/tabular-csv", {
        method: "POST",
        headers: {
          ...headers,
          "X-Tabular-Profile": encodeURIComponent(JSON.stringify(profile)),
        },
        body: file,
      }),
    importTemporalCsv: (file, headers) =>
      requestJson("/api/import/temporal-csv", {
        method: "POST",
        headers,
        body: file,
      }),
    runBatchInference: (
      file,
      scenarioId,
      task,
      targetType = "binary_classification",
    ) =>
      requestJson("/api/infer/batch", {
        method: "POST",
        headers: {
          "Content-Type": "text/csv; charset=utf-8",
          "X-Source-Filename": encodeURIComponent(file.name),
          "X-Scenario-ID": encodeURIComponent(scenarioId),
          "X-Task": task,
          "X-Target-Type": encodeURIComponent(targetType),
        },
        body: file,
      }),
  };
})();
