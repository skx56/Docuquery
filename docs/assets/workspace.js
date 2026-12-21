import { passages, search } from "./search.js";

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

const sources = [];
let worker;

function escapeHtml(value) {
  return String(value)
    .replaceAll("&", "&amp;")
    .replaceAll("<", "&lt;")
    .replaceAll(">", "&gt;");
}

function selectedPages() {
  return sources
    .filter((source) => source.selected)
    .flatMap((source) => source.pages.map((page) => ({ ...page, source: source.source })));
}

function renderSources() {
  sourceCount.textContent = String(sources.length);
  sourceList.innerHTML = sources
    .map(
      (source, index) => `
        <li>
          <input type="checkbox" data-index="${index}" ${source.selected ? "checked" : ""} />
          <div>
            <strong>${escapeHtml(source.source)}</strong>
            <span>${source.pages.length} ${source.pages.length === 1 ? "page" : "pages"}</span>
          </div>
        </li>`
    )
    .join("");
  sourceList.querySelectorAll("input").forEach((input) => {
    input.addEventListener("change", () => {
      sources[Number(input.dataset.index)].selected = input.checked;
      updateSelectionMeta();
    });
  });
  updateSelectionMeta();
}

function updateSelectionMeta() {
  const selected = sources.filter((source) => source.selected);
  const pages = selected.reduce((sum, source) => sum + source.pages.length, 0);
  selectionMeta.textContent = `${selected.length} selected · ${pages} pages`;
  composerSources.textContent = `${selected.length} source${selected.length === 1 ? "" : "s"}`;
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
          <p>${escapeHtml(source.content || source.text || "")}</p>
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

async function readFile(file) {
  if (!/\.(md|txt|pdf)$/i.test(file.name) || file.size > 10 * 1024 * 1024) {
    throw new Error("Choose PDF, TXT or MD files up to 10 MB.");
  }
  if (!/\.pdf$/i.test(file.name)) {
    return [{ page: 1, text: (await file.text()).trim() }];
  }
  const pdfjs = await import("https://cdn.jsdelivr.net/npm/pdfjs-dist@5.4.624/build/pdf.min.mjs");
  pdfjs.GlobalWorkerOptions.workerSrc =
    "https://cdn.jsdelivr.net/npm/pdfjs-dist@5.4.624/build/pdf.worker.min.mjs";
  const pdf = await pdfjs.getDocument({ data: await file.arrayBuffer(), isEvalSupported: false }).promise;
  try {
    if (pdf.numPages > 200) throw new Error("Select a PDF with up to 200 pages.");
    const pages = [];
    for (let page = 1; page <= pdf.numPages; page++) {
      const content = await (await pdf.getPage(page)).getTextContent();
      const text = content.items.map((item) => (item.str || "") + (item.hasEOL ? "\n" : " ")).join("").trim();
      if (text) pages.push({ page, text });
    }
    return pages;
  } finally {
    await pdf.destroy();
  }
}

async function uploadFiles(fileList) {
  const files = [...fileList];
  if (!files.length) return;
  uploadStatus.textContent = `Reading ${files.length} file${files.length === 1 ? "" : "s"}…`;
  try {
    for (const file of files) {
      const pages = (await readFile(file)).filter((page) => page.text);
      if (!pages.length) throw new Error(`${file.name} has no readable text.`);
      sources.unshift({ source: file.name, pages, selected: true });
    }
    uploadStatus.textContent = "Documents are ready to search.";
    renderSources();
  } catch (error) {
    uploadStatus.textContent = error.message || "Could not read that file.";
  }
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
  return article;
}

function updateProgress(card, message, progress) {
  const label = card.querySelector("#progress-message");
  const bar = card.querySelector("#progress-bar");
  const steps = card.querySelector("#progress-steps");
  if (label) label.textContent = message;
  if (bar) bar.style.width = `${progress}%`;
  if (steps) {
    const item = document.createElement("div");
    item.className = "active";
    item.textContent = `${progress}% · ${message}`;
    steps.querySelectorAll(".active").forEach((node) => node.classList.remove("active"));
    steps.appendChild(item);
  }
}

function askReader(docs, question, onStatus) {
  return new Promise((resolve, reject) => {
    worker?.terminate();
    worker = new Worker("assets/reader.js", { type: "module" });
    const timer = setTimeout(() => {
      worker.terminate();
      reject(new Error("The reader timed out."));
    }, 60000);
    worker.onerror = () => {
      clearTimeout(timer);
      reject(new Error("The reader failed."));
    };
    worker.onmessage = ({ data }) => {
      if (data.message) {
        onStatus(data.message);
        return;
      }
      clearTimeout(timer);
      if (data.failed) reject(new Error("The reader failed."));
      else resolve(data);
    };
    worker.postMessage({ docs, question, extract: true, deep: false, previous: "" });
  });
}

async function ask(question) {
  const trimmed = question.trim();
  if (!trimmed) return;
  const pages = selectedPages();
  if (!pages.length) {
    addTurn({
      question: trimmed,
      answer: sources.length ? "Select at least one source." : "Upload a document first.",
      error: true,
    });
    return;
  }

  askButton.disabled = true;
  const progress = showProgress(trimmed);
  try {
    updateProgress(progress, "Checking the question", 12);
    const names = sources.filter((source) => source.selected).map((source) => source.source).join(", ");
    updateProgress(progress, `Searching ${names}`, 35);
    const docs = passages(pages);
    let citations = [];
    let answer = "";
    try {
      const result = await askReader(docs, trimmed, (message) => updateProgress(progress, message, 60));
      citations = (result.refs || []).map((ref) => ({
        source: ref.source,
        page: ref.page,
        content: ref.text,
      }));
      answer = result.answer || "";
    } catch {
      updateProgress(progress, "Using keyword search", 70);
      citations = search(pages, trimmed).map((ref) => ({
        source: ref.source,
        page: ref.page,
        content: ref.text,
      }));
    }
    if (!citations.length) {
      citations = search(pages, trimmed).map((ref) => ({
        source: ref.source,
        page: ref.page,
        content: ref.text,
      }));
    }
    updateProgress(progress, `Found ${citations.length} matching passage${citations.length === 1 ? "" : "s"}`, 85);
    if (!answer) {
      answer = citations.length
        ? citations.map((item) => item.content).join("\n\n")
        : "I couldn't find that in the uploaded documents.";
    }
    progress.remove();
    addTurn({ question: trimmed, answer, citations });
  } catch (error) {
    progress.remove();
    addTurn({ question: trimmed, answer: error.message || "The question could not be answered.", error: true });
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

dropzone.addEventListener("drop", async (event) => {
  event.preventDefault();
  dropzone.classList.remove("dragover");
  await uploadFiles(event.dataTransfer.files);
});
dropzone.addEventListener("dragover", (event) => {
  event.preventDefault();
  dropzone.classList.add("dragover");
});

renderSources();
