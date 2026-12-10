import * as pdfjs from "pdfjs-dist";
import workerSrc from "pdfjs-dist/build/pdf.worker.min.mjs?url";
import { createWorker } from "tesseract.js";

pdfjs.GlobalWorkerOptions.workerSrc = workerSrc;

const MAX_BYTES = 15 * 1024 * 1024;
const MAX_PAGES = 25;
const MAX_OCR_PAGES = 8;

export function assertPdf(file) {
  const name = file.name || "document.pdf";
  const isPdf = file.type === "application/pdf" || name.toLowerCase().endsWith(".pdf");
  if (!isPdf) throw new Error("Choose a PDF file.");
  if (file.size > MAX_BYTES) throw new Error("That PDF is over 15 MB.");
}

export async function extractPdf(data, onProgress) {
  const pdf = await pdfjs.getDocument({ data }).promise;
  const pageCount = Math.min(pdf.numPages, MAX_PAGES);
  const pages = [];
  let ocrPages = 0;
  let worker = null;

  try {
    for (let number = 1; number <= pageCount; number += 1) {
      onProgress?.(`Reading page ${number} of ${pageCount}`);
      const page = await pdf.getPage(number);
      const text = await pageText(page);
      if (text.trim().length >= 30) {
        pages.push(text.trim());
        continue;
      }
      if (ocrPages >= MAX_OCR_PAGES) continue;
      onProgress?.(`Reading a scanned page (${number} of ${pageCount})`);
      worker = worker || (await createWorker("eng"));
      const canvas = await renderPage(page);
      const result = await worker.recognize(canvas);
      ocrPages += 1;
      const scanned = (result.data.text || "").trim();
      if (scanned) pages.push(scanned);
    }
  } finally {
    if (worker) await worker.terminate();
  }

  const skipped = pdf.numPages - pageCount;
  return {
    text: pages.join("\n\n"),
    pageCount,
    ocrPages,
    skipped,
  };
}

async function pageText(page) {
  const content = await page.getTextContent();
  let text = "";
  for (const item of content.items) {
    if (!("str" in item)) continue;
    text += item.str;
    text += item.hasEOL ? "\n" : " ";
  }
  return text;
}

async function renderPage(page) {
  const viewport = page.getViewport({ scale: 1.8 });
  const canvas = document.createElement("canvas");
  canvas.width = Math.ceil(viewport.width);
  canvas.height = Math.ceil(viewport.height);
  const canvasContext = canvas.getContext("2d");
  await page.render({ canvasContext, viewport }).promise;
  return canvas;
}
