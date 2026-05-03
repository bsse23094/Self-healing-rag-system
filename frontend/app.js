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
  return `score ${Number(score).toFixed(3)}`;
}

function renderSources(sources = []) {
  elements.sourceCount.textContent = String(sources.length);

  if (!sources.length) {
    elements.sourceList.innerHTML = '<div class="empty-state">No sources returned</div>';
    return;
  }

  elements.sourceList.innerHTML = sources
    .map((source, index) => {
      const metadata = source.metadata || {};
      const filename = metadata.filename || metadata.source || `Source ${index + 1}`;
      const chunk = metadata.chunk_index ?? "--";
      return `
        <article class="source-item">
          <div class="source-top">
            <div class="source-title">${escapeHtml(filename)} <span>chunk ${escapeHtml(chunk)}</span></div>
            <div class="source-score">${escapeHtml(formatScore(source.score))}</div>
          </div>
          <p class="source-content">${escapeHtml(source.content)}</p>
        </article>
      `;
    })
    .join("");
}

async function loadStatus() {
  try {
    setApiStatus("Online");
    const status = await apiFetch("/vectorstore/status");
    elements.chunkCount.textContent = status.total_chunks;
    elements.collectionName.textContent = status.collection;
    elements.documentsDir.textContent = status.documents_dir;
    setApiStatus("Online");
  } catch (error) {
    setApiStatus("Offline", true);
    elements.chunkCount.textContent = "--";
    elements.collectionName.textContent = "--";
    elements.documentsDir.textContent = error.message;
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
    await loadStatus();
  } catch (error) {
    setIngestState(error.message, "error");
  } finally {
    setBusy(false);
  }
}

async function askQuestion(question) {
  const trimmed = question.trim();
  if (!trimmed || state.busy) return;

  setBusy(true);
  elements.answerStatus.textContent = "Retrieving";
  elements.answerBody.textContent = "Working...";
  elements.gradeReason.textContent = "";
  elements.retryBadge.textContent = "Retries 0";
  renderSources([]);

  try {
    const payload = await apiFetch("/query", {
      method: "POST",
      body: JSON.stringify({ question: trimmed }),
    });

    elements.answerStatus.textContent = payload.status === "give_up" ? "Not enough context" : "Grounded answer";
    elements.answerBody.textContent = payload.answer || "No answer returned.";
    elements.retryBadge.textContent = `Retries ${payload.retries ?? 0}`;
    elements.gradeReason.textContent = payload.grade_reason || "";
    renderSources(payload.sources || []);
    await loadStatus();
  } catch (error) {
    elements.answerStatus.textContent = "Request failed";
    elements.answerBody.textContent = error.message;
    elements.retryBadge.textContent = "Retries 0";
    elements.gradeReason.textContent = "";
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
