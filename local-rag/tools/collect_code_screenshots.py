#!/usr/bin/env python3
"""Keep distinct code screenshots from 1 fps course frames."""

from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import numpy as np
from PIL import Image, ImageOps

FRAMES = Path("/tmp/rag-all-frames")
OUT = Path("/Users/saksham56/Developer/production-rag/video-code-screenshots")
INDEX = OUT / "index.json"
HTML = OUT / "index.html"

# Live keys were visible on camera around this window. Skip the whole span.
SECRET_START = 5 * 3600 + 3 * 60 + 20  # 05:03:20
SECRET_END = 5 * 3600 + 6 * 60 + 40  # 05:06:40

CODE_HINT = re.compile(
    r"\b(def |class |import |from |return |async |await |print\(|uv |pip |"
    r"langchain|langgraph|fastapi|chroma|openai|pydantic|pytest|docker|"
    r"SELECT |CREATE |INSERT |\.py\b|requirements|pyproject)\b",
    re.I,
)
SECRET_HINT = re.compile(
    r"(sk-ant-|sk-proj-|sk-[A-Za-z0-9]{10,}|lsv2_pt_|OPENAI_API_KEY\s*=\s*sk-|"
    r"ANTHROPIC_API_KEY\s*=\s*sk-|LANGCHAIN_API_KEY\s*=\s*lsv2)",
    re.I,
)


def ts(seconds: int) -> str:
    h, rem = divmod(seconds, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}"


def features(path: Path) -> dict:
    im = Image.open(path).convert("RGB")
    full = np.asarray(im).astype(np.int16)
    # Traffic lights move with window chrome, so scan the top-left corner.
    tl = full[0:110, 0:220]
    r, g, b = tl[:, :, 0], tl[:, :, 1], tl[:, :, 2]
    yel = int(((r > 180) & (g > 140) & (b < 120)).sum())
    grn = int(((g > 140) & (r < 150) & (b < 150)).sum())
    vscode = yel > 40 and grn > 40

    small = im.resize((320, 180))
    a = np.asarray(small).astype(np.float32)
    luma = 0.2126 * a[:, :, 0] + 0.7152 * a[:, :, 1] + 0.0722 * a[:, :, 2]
    dark = float((luma < 50).mean())
    light = float((luma > 190).mean())
    gray = np.asarray(im.convert("L").resize((480, 270)), dtype=np.float32)
    edge = float(np.abs(np.diff(gray, axis=1)).mean() + np.abs(np.diff(gray, axis=0)).mean())
    editor = (vscode and dark > 0.45) or (dark > 0.70 and edge > 5.8)
    slide = (not editor) and light > 0.40 and dark < 0.30
    thumb = np.asarray(im.convert("L").resize((96, 54)), dtype=np.float32)
    return {
        "editor": editor,
        "slide": slide,
        "vscode": vscode,
        "dark": dark,
        "light": light,
        "edge": edge,
        "yel": yel,
        "grn": grn,
        "thumb": thumb,
    }


def ocr(path: Path, invert: bool = False) -> str:
    preview = OUT / "_ocr" / "preview.jpg"
    preview.parent.mkdir(parents=True, exist_ok=True)
    try:
        im = Image.open(path).convert("RGB").resize((1280, 720))
        if invert:
            im = ImageOps.invert(im)
        im.save(preview, quality=80)
        result = subprocess.run(
            ["tesseract", str(preview), "stdout", "--psm", "6"],
            check=False,
            capture_output=True,
            text=True,
            timeout=20,
        )
        return result.stdout or ""
    except Exception:
        return ""


def looks_like_code(text: str) -> bool:
    if CODE_HINT.search(text):
        return True
    lines = [ln.strip() for ln in text.splitlines() if ln.strip()]
    if len(lines) < 4:
        return False
    codey = sum(
        1
        for ln in lines
        if any(tok in ln for tok in ("=", "(", ")", "{", "}", ":", "def", "import"))
    )
    return codey >= 4


def similar(a: np.ndarray, b: np.ndarray) -> bool:
    return float(np.mean(np.abs(a - b))) < 6.5


def main() -> None:
    frames = sorted(FRAMES.glob("f_*.jpg"))
    if not frames:
        raise SystemExit("no frames found")

    if OUT.exists():
        shutil.rmtree(OUT)
    (OUT / "editor").mkdir(parents=True)
    (OUT / "slides-with-code").mkdir(parents=True)

    kept = []
    last_thumb = None
    skipped_secret = 0
    skipped_dup = 0
    skipped_other = 0

    for i, path in enumerate(frames, start=1):
        seconds = i - 1
        if SECRET_START <= seconds <= SECRET_END:
            skipped_secret += 1
            continue

        feat = features(path)
        kind = None
        text = ""

        if feat["editor"]:
            kind = "editor"
        elif feat["slide"]:
            kind = "slide-candidate"
        else:
            skipped_other += 1
            continue

        if last_thumb is not None and similar(feat["thumb"], last_thumb):
            skipped_dup += 1
            continue

        text = ocr(path, invert=kind != "slide-candidate")
        if SECRET_HINT.search(text):
            skipped_secret += 1
            continue
        if kind == "slide-candidate":
            if not looks_like_code(text):
                skipped_other += 1
                last_thumb = feat["thumb"]
                continue
            kind = "slides-with-code"

        stamp = ts(seconds)
        dest_name = f"{stamp.replace(':', '')}_{kind}.jpg"
        dest = OUT / kind / dest_name
        shutil.copy2(path, dest)
        kept.append(
            {
                "time": stamp,
                "seconds": seconds,
                "kind": kind,
                "file": str(dest.relative_to(OUT)),
            }
        )
        last_thumb = feat["thumb"]

        if i % 500 == 0:
            print(f"processed {i}/{len(frames)} kept={len(kept)}", flush=True)

    INDEX.write_text(json.dumps(kept, indent=2))
    cards = "\n".join(
        f'<figure><img src="{item["file"]}" loading="lazy" alt="{item["time"]}">'
        f"<figcaption>{item['time']} · {item['kind']}</figcaption></figure>"
        for item in kept
    )
    HTML.write_text(
        f"""<!doctype html>
<html lang="en"><head><meta charset="utf-8">
<title>Course code screenshots</title>
<style>
body {{ font-family: sans-serif; background:#111; color:#eee; margin:24px; }}
.grid {{ display:grid; grid-template-columns:repeat(auto-fill,minmax(420px,1fr)); gap:16px; }}
img {{ width:100%; border:1px solid #333; }}
figcaption {{ margin-top:6px; color:#bbb; }}
</style></head>
<body>
<h1>Code screenshots from the course video</h1>
<p>{len(kept)} distinct frames. Open any image to read the code.</p>
<div class="grid">{cards}</div>
</body></html>
"""
    )
    print(
        json.dumps(
            {
                "frames": len(frames),
                "kept": len(kept),
                "editor": sum(1 for x in kept if x["kind"] == "editor"),
                "slides_with_code": sum(1 for x in kept if x["kind"] == "slides-with-code"),
                "skipped_secret": skipped_secret,
                "skipped_dup": skipped_dup,
                "skipped_other": skipped_other,
                "out": str(OUT),
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
