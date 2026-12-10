import "./style.css";
import { ask, buildIndex, loadModels, modelsReady } from "./engine.js";
import { assertPdf, extractPdf } from "./pdf.js";

const fileInput = document.querySelector("#file");
const drop = document.querySelector("#drop");
const sampleButton = document.querySelector("#sample");
const clearButton = document.querySelector("#clear");
const fileMeta = document.querySelector("#file-meta");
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
  fileMeta.textContent = "";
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
  renderTranscript();
  setBusy(true);
  setStatus("Searching the document…");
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
  fileMeta.textContent = file.name;
  try {
    const bytes = new Uint8Array(await file.arrayBuffer());
    const extracted = await extractPdf(bytes, (label) => setStatus(label));
    if (!extracted.text.trim()) {
      throw new Error("No text could be read from that PDF.");
    }
    setStatus("Indexing the document…");
    index = await buildIndex(extracted.text);
    const pageLabel = extracted.pageCount === 1 ? "1 page" : `${extracted.pageCount} pages`;
    const extra = [
      extracted.ocrPages ? `${extracted.ocrPages} scanned` : "",
      extracted.skipped ? `${extracted.skipped} left unread` : "",
    ].filter(Boolean);
    fileMeta.textContent = [file.name, pageLabel, extra.join(", ")].filter(Boolean).join(" · ");
    clearButton.hidden = false;
    setStatus("Ask a question about this PDF.");
    renderTranscript();
  } catch (error) {
    index = [];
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
    heading.textContent = index.length ? "Ask this document a question." : "Open a PDF, then ask it something.";
    const copy = document.createElement("p");
    copy.textContent = index.length
      ? "Answers come from the text in the file you just opened."
      : "A short invoice is included if you want to see it work before using your own file.";
    empty.append(heading, copy);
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
    text.textContent = message.text;
    body.append(text);
    if (message.source) {
      const source = document.createElement("p");
      source.className = "source";
      source.textContent = message.source;
      body.append(source);
    }
    row.append(body);
    transcript.append(row);
  }
  transcript.scrollTop = transcript.scrollHeight;
}

function setBusy(value) {
  busy = value;
  syncComposer();
}

function syncComposer() {
  const enabled = ready && !busy && index.length > 0;
  questionInput.disabled = !enabled;
  submitButton.disabled = !enabled;
  sampleButton.disabled = busy || !ready;
  fileInput.disabled = busy || !ready;
}

function setStatus(text, isError = false) {
  status.textContent = text;
  status.classList.toggle("bad", isError);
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
