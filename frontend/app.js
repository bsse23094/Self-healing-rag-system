const state = {
  busy: false,
};


const elements = {
  apiStatus: document.querySelector("#apiStatus"),
  chunkCount: document.querySelector("#chunkCount"),
  collectionName: document.querySelector("#collectionName"),
  documentsDir: document.querySelector("#documentsDir"),
  ingestStatus: document.querySelector("#ingestStatus"),
  ingestMessage: document.querySelector("#ingestMessage"),
  ingestButton: document.querySelector("#ingestButton"),
  resetStore: document.querySelector("#resetStore"),
  refreshStatusButton: document.querySelector("#refreshStatusButton"),
  presetList: document.querySelector("#presetList"),
  queryForm: document.querySelector("#queryForm"),
  questionInput: document.querySelector("#questionInput"),
  clearButton: document.querySelector("#clearButton"),
  askButton: document.querySelector("#askButton"),
  answerStatus: document.querySelector("#answerStatus"),
  answerBody: document.querySelector("#answerBody"),
  retryBadge: document.querySelector("#retryBadge"),
  gradeReason: document.querySelector("#gradeReason"),
  finalQueryValue: document.querySelector("#finalQueryValue"),
  runQuestion: document.querySelector("#runQuestion"),
  runResult: document.querySelector("#runResult"),
  runSources: document.querySelector("#runSources"),
  runRetries: document.querySelector("#runRetries"),
  flowNarrative: document.querySelector("#flowNarrative"),
  flowSteps: document.querySelectorAll(".flow-step"),
  sourceCount: document.querySelector("#sourceCount"),
  sourceList: document.querySelector("#sourceList"),
};

function setBusy(isBusy) {
  state.busy = isBusy;
  elements.askButton.disabled = isBusy;
  elements.ingestButton.disabled = isBusy;
  elements.refreshStatusButton.disabled = isBusy;
}

function setApiStatus(label, isError = false) {
  elements.apiStatus.textContent = label;
  elements.apiStatus.classList.toggle("is-error", isError);
}

function setIngestState(label, mode = "ready") {
  elements.ingestMessage.textContent = label;
  elements.ingestStatus.classList.toggle("is-busy", mode === "busy");
  elements.ingestStatus.classList.toggle("is-error", mode === "error");
}

function clearFlow() {
  elements.flowSteps.forEach((step) => {
    step.classList.remove("is-active", "is-done", "is-warning", "is-error");
  });
}

function markFlow(stepName, statusClass) {
  const step = document.querySelector(`.flow-step[data-step="${stepName}"]`);
  if (!step) return;
  step.classList.remove("is-active", "is-done", "is-warning", "is-error");
  if (statusClass) {
    step.classList.add(statusClass);
  }
}

async function apiFetch(path, options = {}) {
  const response = await fetch(path, {
    headers: {
      "Content-Type": "application/json",
      ...(options.headers || {}),
    },
    ...options,
  });

  const contentType = response.headers.get("content-type") || "";
  const payload = contentType.includes("application/json")
    ? await response.json()
    : await response.text();

  if (!response.ok) {
    const message = typeof payload === "object" && payload.detail
      ? payload.detail
      : "Request failed";
    throw new Error(message);
  }

  return payload;
}

function escapeHtml(value) {
  return String(value ?? "")
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;")
    .replaceAll('"', "&quot;")
    .replaceAll("'", "&#039;");
}

function formatScore(score) {
  if (score === null || score === undefined || Number.isNaN(Number(score))) {
    return "score --";
  }
  return Number(score).toFixed(3);
}

function scoreLabel(score) {
  const numeric = Number(score);
  if (Number.isNaN(numeric)) return { text: "Unknown", tone: "unknown" };
  if (numeric <= 0.35) return { text: "High match", tone: "high" };
  if (numeric <= 0.55) return { text: "Medium match", tone: "medium" };
  return { text: "Low match", tone: "low" };
}

function renderSources(sources = []) {
  elements.sourceCount.textContent = String(sources.length);
  elements.runSources.textContent = String(sources.length);

  if (!sources.length) {
    elements.sourceList.innerHTML = '<div class="empty-state">No sources returned for this run.</div>';
    return;
  }

  elements.sourceList.innerHTML = sources
    .map((source, index) => {
      const metadata = source.metadata || {};
      const filename = metadata.filename || metadata.source || `Source ${index + 1}`;
      const chunk = metadata.chunk_index ?? "--";
      const distance = formatScore(source.score);
      const relevance = scoreLabel(source.score);
      const preview = String(source.content || "").slice(0, 220);
      return `
        <details class="source-item" ${index === 0 ? "open" : ""}>
          <summary class="source-top">
            <div class="source-title-row">
              <div class="source-rank">#${index + 1}</div>
              <div class="source-title">${escapeHtml(filename)} <span>chunk ${escapeHtml(chunk)}</span></div>
            </div>
            <div class="source-meta">
              <span class="match-badge ${escapeHtml(relevance.tone)}">${escapeHtml(relevance.text)}</span>
              <span class="source-score">distance ${escapeHtml(distance)}</span>
            </div>
          </summary>
          <p class="source-preview">${escapeHtml(preview)}${source.content && source.content.length > 220 ? "..." : ""}</p>
          <p class="source-content">${escapeHtml(source.content)}</p>
        </details>
      `;
    })
    .join("");
}

async function loadStatus(options = {}) {
  const preserveNarrative = Boolean(options.preserveNarrative);
  try {
    setApiStatus("Online");
    const status = await apiFetch("/vectorstore/status");
    elements.chunkCount.textContent = status.total_chunks;
    elements.collectionName.textContent = status.collection;
    elements.documentsDir.textContent = status.documents_dir;
    setApiStatus("Online");
    if (!preserveNarrative) {
      if (Number(status.total_chunks || 0) > 0) {
        elements.flowNarrative.textContent = "Ready: documents indexed";
      } else {
        elements.flowNarrative.textContent = "Vector store is empty: ingest documents first";
      }
    }
  } catch (error) {
    setApiStatus("Offline", true);
    elements.chunkCount.textContent = "--";
    elements.collectionName.textContent = "--";
    elements.documentsDir.textContent = error.message;
    elements.flowNarrative.textContent = "Backend unreachable";
  }
}

async function ingestDocuments() {
  if (state.busy) return;

  setBusy(true);
  setIngestState("Ingesting", "busy");

  try {
    const payload = await apiFetch("/ingest", {
      method: "POST",
      body: JSON.stringify({
        reset: elements.resetStore.checked,
      }),
    });
    setIngestState(`Stored ${payload.total_chunks} chunks`);
    elements.flowNarrative.textContent = `Indexed ${payload.total_chunks} chunks`;
    await loadStatus();
  } catch (error) {
    setIngestState(error.message, "error");
    elements.flowNarrative.textContent = "Ingestion failed";
  } finally {
    setBusy(false);
  }
}

async function askQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed || state.busy) return;

  setBusy(true);
  clearFlow();
  markFlow("retrieve", "is-active");
  elements.flowNarrative.textContent = "Step 1/3: searching for relevant chunks";
  elements.runQuestion.textContent = trimmed;
  elements.runResult.textContent = "Running";
  elements.runSources.textContent = "0";
  elements.runRetries.textContent = "0";
  elements.answerStatus.textContent = "Retrieving";
  elements.answerBody.textContent = "Working...";
  elements.gradeReason.textContent = "";
  elements.finalQueryValue.textContent = "--";
  elements.retryBadge.textContent = "Retries 0";
  renderSources([]);

  try {
    const payload = await apiFetch("/query", {
      method: "POST",
      body: JSON.stringify({ question: trimmed }),
    });

    const retries = Number(payload.retries || 0);
    const gaveUp = payload.status === "give_up";

    markFlow("retrieve", "is-done");
    markFlow("generate", "is-active");
    elements.flowNarrative.textContent = "Step 2/3: generating answer from sources";
    markFlow("generate", "is-done");
    markFlow("grade", "is-active");
    elements.flowNarrative.textContent = "Step 3/3: validating answer grounding";
    markFlow("grade", gaveUp ? "is-warning" : "is-done");
    if (retries > 0) {
      markFlow("rewrite", "is-done");
    }
    markFlow("complete", gaveUp ? "is-warning" : "is-done");

    elements.answerStatus.textContent = gaveUp ? "Not enough context" : "Grounded answer";
    elements.answerBody.textContent = payload.answer || "No answer returned.";
    elements.retryBadge.textContent = `Retries ${retries}`;
    elements.finalQueryValue.textContent = payload.final_query || trimmed;
    elements.gradeReason.textContent = payload.grade_reason || "";
    elements.runRetries.textContent = String(retries);
    elements.runResult.textContent = gaveUp ? "Fallback response" : "Grounded answer";
    renderSources(payload.sources || []);
    if (gaveUp) {
      elements.flowNarrative.textContent = `Finished: not enough support after ${retries} retries`;
    } else if (retries > 0) {
      elements.flowNarrative.textContent = `Finished: recovered after ${retries} ${retries === 1 ? "retry" : "retries"}`;
    } else {
      elements.flowNarrative.textContent = "Finished: answer grounded on first pass";
    }
    await loadStatus({ preserveNarrative: true });
  } catch (error) {
    clearFlow();
    markFlow("complete", "is-error");
    elements.answerStatus.textContent = "Request failed";
    elements.answerBody.textContent = error.message;
    elements.finalQueryValue.textContent = "--";
    elements.retryBadge.textContent = "Retries 0";
    elements.gradeReason.textContent = "";
    elements.flowNarrative.textContent = "Query request failed";
    elements.runResult.textContent = "Failed";
    elements.runSources.textContent = "0";
    elements.runRetries.textContent = "0";
    renderSources([]);
  } finally {
    setBusy(false);
  }
}

elements.refreshStatusButton.addEventListener("click", loadStatus);
elements.ingestButton.addEventListener("click", ingestDocuments);

elements.clearButton.addEventListener("click", () => {
  elements.questionInput.value = "";
  elements.questionInput.focus();
});

elements.queryForm.addEventListener("submit", (event) => {
  event.preventDefault();
  askQuestion(elements.questionInput.value);
});

elements.presetList.addEventListener("click", (event) => {
  const button = event.target.closest("button[data-question]");
  if (!button) return;
  elements.questionInput.value = button.dataset.question;
  askQuestion(button.dataset.question);
});

loadStatus();
clearFlow();
