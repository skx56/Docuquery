import "./style.css";
import { ask, buildIndex, loadModels, modelsReady } from "./engine.js";
import { assertPdf, extractPdf } from "./pdf.js";

const fileInput = document.querySelector("#file");
const drop = document.querySelector("#drop");
const sampleButton = document.querySelector("#sample");
const clearButton = document.querySelector("#clear");
const fileCard = document.querySelector("#file-card");
const fileName = document.querySelector("#file-name");
const fileDetail = document.querySelector("#file-detail");
const readyPill = document.querySelector("#ready-pill");
const statusDot = document.querySelector("#status-dot");
const status = document.querySelector("#status");
const bar = document.querySelector("#bar");
const transcript = document.querySelector("#transcript");
const form = document.querySelector("#ask");
const questionInput = document.querySelector("#question");
const submitButton = document.querySelector("#submit");

const messages = [];
let index = [];
let busy = false;
let ready = false;

const suggestions = [
  "What is the invoice number?",
  "When is payment due?",
  "What is the amount due?",
];

setStatus("Preparing the reading models…");
renderTranscript();
syncComposer();
loadModels((update) => {
  setStatus(update.label);
  setBar(update.ratio);
})
  .then(() => {
    ready = true;
    setStatus("Ready for a PDF.");
    setBar(1);
    syncComposer();
  })
  .catch(() => {
    setStatus("The reading models could not be downloaded. Check the connection and reload the page.", true);
    setBar(0);
  });

fileInput.addEventListener("change", () => {
  const file = fileInput.files?.[0];
  if (file) ingest(file);
  fileInput.value = "";
});

drop.addEventListener("dragover", (event) => {
  event.preventDefault();
  drop.classList.add("hot");
});
drop.addEventListener("dragleave", () => drop.classList.remove("hot"));
drop.addEventListener("drop", (event) => {
  event.preventDefault();
  drop.classList.remove("hot");
  const file = event.dataTransfer?.files?.[0];
  if (file) ingest(file);
});

sampleButton.addEventListener("click", async () => {
  if (busy || !ready) return;
  try {
    setBusy(true);
    setStatus("Fetching the sample invoice…");
    const response = await fetch(`${import.meta.env.BASE_URL}sample-invoice.pdf`);
    if (!response.ok) throw new Error("The sample invoice is unavailable.");
    const blob = await response.blob();
    await ingest(new File([blob], "sample-invoice.pdf", { type: "application/pdf" }));
  } catch (error) {
    setStatus(error.message || "The sample invoice could not be opened.", true);
    setBusy(false);
    syncComposer();
  }
});

clearButton.addEventListener("click", () => {
  index = [];
  messages.length = 0;
  showFile("", "");
  clearButton.hidden = true;
  setStatus(ready ? "Ready for a PDF." : "Preparing the reading models…");
  renderTranscript();
  syncComposer();
});

form.addEventListener("submit", async (event) => {
  event.preventDefault();
  const question = questionInput.value.trim();
  if (!question || busy || !index.length) return;
  questionInput.value = "";
  messages.push({ role: "user", text: question });
  setBusy(true);
  setStatus("Searching the document…");
  renderTranscript();
  try {
    const result = await ask(question, index);
    messages.push({ role: "bot", text: result.answer, source: result.matched ? result.source : "" });
    setStatus("Ready for another question.");
  } catch {
    messages.push({
      role: "bot",
      text: "That question could not be answered. Try again in a moment.",
      source: "",
    });
    setStatus("The question failed.", true);
  } finally {
    setBusy(false);
    renderTranscript();
    syncComposer();
    questionInput.focus();
  }
});

async function ingest(file) {
  try {
    assertPdf(file);
  } catch (error) {
    setStatus(error.message, true);
    return;
  }
  if (!modelsReady()) {
    setStatus("The reading models are still downloading.", true);
    return;
  }

  setBusy(true);
  messages.length = 0;
  index = [];
  renderTranscript();
  clearButton.hidden = true;
  showFile(file.name, "Reading…");
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const extracted = await extractPdf(bytes, (label) => setStatus(label));
    if (!extracted.text.trim()) {
      throw new Error("No text could be read from that PDF.");
    }
    setStatus("Indexing the document…");
    index = await buildIndex(extracted.text);
    const pageLabel = extracted.pageCount === 1 ? "1 page" : `${extracted.pageCount} pages`;
    const passageLabel = index.length === 1 ? "1 passage" : `${index.length} passages`;
    const extra = [
      extracted.ocrPages ? `${extracted.ocrPages} scanned` : "",
      extracted.skipped ? `${extracted.skipped} left unread` : "",
    ].filter(Boolean);
    showFile(file.name, [pageLabel, passageLabel, extra.join(", ")].filter(Boolean).join(" · "));
    clearButton.hidden = false;
    setStatus("Ask a question about this PDF.");
    renderTranscript();
  } catch (error) {
    index = [];
    showFile("", "");
    clearButton.hidden = true;
    setStatus(error.message || "That PDF could not be read.", true);
  } finally {
    setBusy(false);
    syncComposer();
  }
}

function renderTranscript() {
  transcript.replaceChildren();
  if (!messages.length) {
    const empty = document.createElement("div");
    empty.className = "empty";
    const heading = document.createElement("h2");
    heading.textContent = busy
      ? "Reading the document."
      : index.length
        ? "Ask this document a question."
        : "Open a PDF, then ask it something.";
    const copy = document.createElement("p");
    copy.className = "lede";
    copy.textContent = index.length
      ? "Each answer is taken from a passage in the file you opened."
      : "Start with the sample invoice, or drop in a file of your own.";
    empty.append(heading, copy);
    if (!index.length && !busy) {
      const steps = document.createElement("ol");
      steps.className = "steps";
      for (const [title, detail] of [
        ["Open", "A PDF, including a scanned page."],
        ["Ask", "Something the document actually says."],
        ["Read", "The answer, with the passage it came from."],
      ]) {
        const item = document.createElement("li");
        const name = document.createElement("strong");
        name.textContent = title;
        const note = document.createElement("span");
        note.textContent = detail;
        item.append(name, note);
        steps.append(item);
      }
      empty.append(steps);
    }
    if (index.length) {
      const row = document.createElement("div");
      row.className = "suggestions";
      for (const suggestion of suggestions) {
        const chip = document.createElement("button");
        chip.type = "button";
        chip.className = "chip";
        chip.textContent = suggestion;
        chip.addEventListener("click", () => {
          questionInput.value = suggestion;
          form.requestSubmit();
        });
        row.append(chip);
      }
      empty.append(row);
    }
    transcript.append(empty);
    return;
  }

  for (const message of messages) {
    const row = document.createElement("div");
    row.className = `bubble ${message.role}`;
    const body = document.createElement("div");
    body.className = "body";
    const text = document.createElement("p");
    text.className = message.role === "bot" ? "answer" : "";
    text.textContent = message.text;
    body.append(text);
    if (message.source && message.source !== message.text) {
      const cite = document.createElement("p");
      cite.className = "cite";
      cite.textContent = "From the document";
      const source = document.createElement("p");
      source.className = "source";
      source.textContent = message.source;
      body.append(cite, source);
    }
    row.append(body);
    transcript.append(row);
  }
  if (busy && messages.at(-1)?.role === "user") {
    const pending = document.createElement("div");
    pending.className = "bubble bot";
    const thinking = document.createElement("div");
    thinking.className = "thinking";
    thinking.setAttribute("role", "status");
    thinking.setAttribute("aria-label", "Searching the document");
    for (let mark = 0; mark < 3; mark += 1) thinking.append(document.createElement("i"));
    pending.append(thinking);
    transcript.append(pending);
  }
  transcript.scrollTop = transcript.scrollHeight;
}

function showFile(name, detail) {
  fileName.textContent = name;
  fileDetail.textContent = detail;
  fileCard.hidden = !name;
}

function setBusy(value) {
  busy = value;
  syncComposer();
}

function syncComposer() {
  const enabled = ready && !busy && index.length > 0;
  questionInput.disabled = !enabled;
  submitButton.disabled = !enabled;
  questionInput.placeholder = enabled ? "Ask a question about this PDF" : "Open a PDF to ask a question";
  sampleButton.disabled = busy || !ready;
  fileInput.disabled = busy || !ready;
  readyPill.hidden = !(ready && index.length && !busy);
  paintDot();
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("bad", isError);
  paintDot();
}

function paintDot() {
  statusDot.className = "dot";
  if (status.classList.contains("bad")) statusDot.classList.add("bad");
  else if (busy || !ready) statusDot.classList.add("wait");
  else statusDot.classList.add("ready");
}

function setBar(ratio) {
  const value = Number.isFinite(ratio) ? ratio : 0;
  const track = document.querySelector("#bar-track");
  if (value <= 0 || value >= 1) {
    track.hidden = true;
    return;
  }
  track.hidden = false;
  bar.style.width = `${Math.round(value * 100)}%`;
}
