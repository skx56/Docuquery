const hero = document.getElementById("hero");
const thread = document.getElementById("thread");
const form = document.getElementById("ask-form");
const questionInput = document.getElementById("question");
const askButton = document.getElementById("ask-button");
const sourceList = document.getElementById("source-list");
const sourceCount = document.getElementById("source-count");
const selectionMeta = document.getElementById("selection-meta");
const composerSources = document.getElementById("composer-sources");
const uploadStatus = document.getElementById("upload-status");
const fileInput = document.getElementById("file-input");
const dropzone = document.getElementById("dropzone");

let sources = [];

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function selectedSources() {
  return [...sourceList.querySelectorAll("input:checked")].map((input) => input.value);
}

function updateSelectionMeta() {
  const selected = selectedSources().length;
  const chunks = sources
    .filter((source) => selectedSources().includes(source.source))
    .reduce((sum, source) => sum + source.chunks, 0);
  selectionMeta.textContent = `${selected} selected · ${chunks} chunks`;
  composerSources.textContent = `${selected} source${selected === 1 ? "" : "s"}`;
}

function renderSources(nextSources) {
  sources = nextSources;
  sourceCount.textContent = String(sources.length);
  sourceList.innerHTML = sources
    .map(
      (source) => `
        <li>
          <input type="checkbox" value="${escapeHtml(source.source)}" checked />
          <div>
            <strong>${escapeHtml(source.source)}</strong>
            <span>${source.chunks} ${source.chunks === 1 ? "chunk" : "chunks"}</span>
          </div>
        </li>`
    )
    .join("");
  sourceList.querySelectorAll("input").forEach((input) => {
    input.addEventListener("change", updateSelectionMeta);
  });
  updateSelectionMeta();
}

function showHero() {
  hero.hidden = false;
  thread.hidden = true;
  thread.innerHTML = "";
}

function renderCitations(citations) {
  if (!citations.length) return "";
  return `<div class="sources">${citations
    .map(
      (source) => `
        <details>
          <summary>${escapeHtml(source.source)} · page ${source.page ?? "?"}</summary>
          <p>${escapeHtml(source.content)}</p>
        </details>`
    )
    .join("")}</div>`;
}

function addTurn({ question, answer, citations, error }) {
  hero.hidden = true;
  thread.hidden = false;
  const article = document.createElement("article");
  article.className = "turn";
  article.innerHTML = `
    <p class="question">${escapeHtml(question)}</p>
    <p class="answer ${error ? "error" : ""}">${escapeHtml(answer)}</p>
    ${error ? "" : renderCitations(citations || [])}
  `;
  thread.appendChild(article);
  article.scrollIntoView({ behavior: "smooth", block: "end" });
}

async function refreshDocuments() {
  const response = await fetch("/documents");
  const body = await response.json();
  renderSources(body.sources || []);
}

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  uploadStatus.textContent = `Indexing ${files.length} file${files.length === 1 ? "" : "s"}…`;
  for (const file of files) {
    const data = new FormData();
    data.append("file", file);
    const response = await fetch("/documents/upload", { method: "POST", body: data });
    const body = await response.json();
    if (!response.ok) {
      uploadStatus.textContent = body.detail || `Could not index ${file.name}.`;
      return;
    }
  }
  uploadStatus.textContent = "Documents are ready to search.";
  await refreshDocuments();
}

function showProgress(question) {
  hero.hidden = true;
  thread.hidden = false;
  const article = document.createElement("article");
  article.className = "turn progress-card";
  article.innerHTML = `
    <p class="question">${escapeHtml(question)}</p>
    <strong id="progress-message">Starting the search</strong>
    <div class="progress-track"><i id="progress-bar"></i></div>
    <div class="progress-steps" id="progress-steps"></div>
  `;
  thread.appendChild(article);
  article.scrollIntoView({ behavior: "smooth", block: "end" });
  return article;
}

function updateProgress(card, event) {
  const message = card.querySelector("#progress-message");
  const bar = card.querySelector("#progress-bar");
  const steps = card.querySelector("#progress-steps");
  if (message) message.textContent = event.message || "Working";
  if (bar) bar.style.width = `${event.progress || 0}%`;
  if (steps && event.message) {
    const item = document.createElement("div");
    item.className = "active";
    item.textContent = `${event.progress || 0}% · ${event.message}`;
    steps.querySelectorAll(".active").forEach((node) => node.classList.remove("active"));
    steps.appendChild(item);
  }
}

async function ask(question) {
  const trimmed = question.trim();
  if (!trimmed) return;
  askButton.disabled = true;
  const progressCard = showProgress(trimmed);
  try {
    const response = await fetch("/ask/stream", {
      method: "POST",
      headers: { "Content-Type": "application/json" },
      body: JSON.stringify({ question: trimmed }),
    });
    if (!response.ok || !response.body) {
      progressCard.remove();
      addTurn({
        question: trimmed,
        answer: "The question could not be answered.",
        error: true,
      });
      return;
    }

    const reader = response.body.getReader();
    const decoder = new TextDecoder();
    let buffer = "";
    let result = null;
    let failure = "";

    while (true) {
      const { value, done } = await reader.read();
      if (done) break;
      buffer += decoder.decode(value, { stream: true });
      const parts = buffer.split("\n\n");
      buffer = parts.pop() || "";
      for (const part of parts) {
        const line = part.split("\n").find((entry) => entry.startsWith("data: "));
        if (!line) continue;
        const event = JSON.parse(line.slice(6));
        if (event.result) result = event.result;
        else if (event.stage === "error") failure = event.message;
        else updateProgress(progressCard, event);
      }
    }

    progressCard.remove();
    if (failure || !result) {
      addTurn({
        question: trimmed,
        answer: failure || "The question could not be answered.",
        error: true,
      });
      return;
    }
    const allowed = new Set(selectedSources());
    const citations = (result.sources || []).filter((source) => allowed.has(source.source));
    addTurn({ question: trimmed, answer: result.answer, citations });
  } catch (error) {
    progressCard.remove();
    addTurn({
      question: trimmed,
      answer: "The local server is not reachable.",
      error: true,
    });
  } finally {
    askButton.disabled = false;
  }
}

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value;
  questionInput.value = "";
  await ask(question);
});

questionInput.addEventListener("keydown", (event) => {
  if (event.key === "Enter" && !event.shiftKey) {
    event.preventDefault();
    form.requestSubmit();
  }
});

fileInput.addEventListener("change", async (event) => {
  await uploadFiles(event.target.files);
  event.target.value = "";
});

document.getElementById("hero-upload").addEventListener("click", () => fileInput.click());
document.getElementById("clip-upload").addEventListener("click", () => fileInput.click());
document.getElementById("new-chat").addEventListener("click", showHero);
document.getElementById("sidebar-toggle").addEventListener("click", () => {
  const app = document.getElementById("app");
  const collapsed = app.classList.toggle("sidebar-collapsed");
  document.getElementById("sidebar-toggle").setAttribute("aria-expanded", String(!collapsed));
});

const architectureModal = document.getElementById("architecture-modal");
function setArchitectureOpen(open) {
  architectureModal.hidden = !open;
}
document.getElementById("open-architecture").addEventListener("click", () => setArchitectureOpen(true));
document.getElementById("close-architecture").addEventListener("click", () => setArchitectureOpen(false));
architectureModal.addEventListener("click", (event) => {
  if (event.target === architectureModal) setArchitectureOpen(false);
});
document.addEventListener("keydown", (event) => {
  if (event.key === "Escape") setArchitectureOpen(false);
});

["dragenter", "dragover"].forEach((name) => {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.add("dragover");
  });
});
["dragleave", "drop"].forEach((name) => {
  dropzone.addEventListener(name, (event) => {
    event.preventDefault();
    dropzone.classList.remove("dragover");
  });
});
dropzone.addEventListener("drop", async (event) => {
  await uploadFiles(event.dataTransfer.files);
});

refreshDocuments().catch(() => {
  uploadStatus.textContent = "Could not load indexed documents.";
});
