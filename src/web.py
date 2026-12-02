"""FastAPI interactive web dashboard for KitCheck 2x3 parts tray inspection."""

from __future__ import annotations

import base64
import io
import sys
from pathlib import Path

from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import HTMLResponse, JSONResponse
from PIL import Image

SRC_DIR = Path(__file__).resolve().parent
if str(SRC_DIR) not in sys.path:
    sys.path.insert(0, str(SRC_DIR))

from app import annotate, evaluate_tray, parse_recipe
from dataset import ROOT
from model import DEFAULT_MODEL, load_model, prepare_tray

SAMPLE_TRAYS = [
    ("Khay đủ (val)", "dataset/val/session-203-00.jpg"),
    ("Khay thiếu B3 (val)", "dataset/val/session-203-03.jpg"),
    ("Khay nhiều ô trống (val)", "dataset/val/session-201-04.jpg"),
    ("Khay có chi tiết mờ (val)", "dataset/val/session-205-07.jpg"),
]

HTML_PAGE = """<!doctype html>
<html lang="vi">
<head>
<meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>KitCheck · Kiểm khay linh kiện 2×3</title>
<style>
  :root {
    --bg: #f4f6f3; --card: #ffffff; --ink: #142822; --muted: #52675f;
    --line: #d8e0da; --accent: #196342; --warn: #b25e09; --bad: #a72e21;
    --okbg: #e7f4ec; --warnbg: #fdf1e2; --badbg: #fbe9e7;
  }
  * { box-sizing: border-box; }
  body { margin: 0; font-family: system-ui, -apple-system, Segoe UI, Roboto, sans-serif;
         background: var(--bg); color: var(--ink); line-height: 1.45; }
  header { padding: 18px 28px; border-bottom: 1px solid var(--line); background: var(--card);
           display: flex; flex-wrap: wrap; align-items: center; justify-content: space-between; gap: 12px; }
  header h1 { margin: 0; font-size: 1.35rem; }
  header .meta { font-size: 0.9rem; color: var(--muted); }
  main { max-width: 1120px; margin: 22px auto; padding: 0 18px;
         display: grid; grid-template-columns: 350px 1fr; gap: 20px; align-items: start; }
  @media (max-width: 860px) { main { grid-template-columns: 1fr; } }
  .card { background: var(--card); border: 1px solid var(--line); border-radius: 14px; padding: 18px; }
  .card h2 { margin: 0 0 12px; font-size: 1.05rem; }
  .group { margin-bottom: 14px; }
  label.title { display: block; font-weight: 600; font-size: 0.9rem; margin-bottom: 6px; }
  input[type=file] { width: 100%; padding: 8px; border: 1px dashed var(--line); border-radius: 8px; background: #fafcfa; }
  .samples { display: flex; flex-wrap: wrap; gap: 6px; }
  .btn { cursor: pointer; border: 1px solid var(--line); background: #fff; color: var(--ink);
         border-radius: 8px; padding: 7px 11px; font-size: 0.85rem; font-weight: 500; }
  .btn:hover { border-color: var(--accent); color: var(--accent); }
  .btn.primary { background: var(--accent); color: #fff; border-color: var(--accent); width: 100%; padding: 10px; font-size: 0.95rem; font-weight: 600; }
  .recipe-grid { display: grid; grid-template-columns: repeat(3, 1fr); gap: 8px; margin-top: 8px; }
  .recipe-grid input { width: 100%; padding: 6px 8px; border: 1px solid var(--line); border-radius: 6px; }
  .banner { padding: 14px 16px; border-radius: 10px; margin-bottom: 14px; border: 1px solid transparent; }
  .banner.ready { background: var(--okbg); border-color: #b7dec6; color: var(--accent); }
  .banner.refill { background: var(--badbg); border-color: #f3c1ba; color: var(--bad); }
  .banner.mismatch { background: var(--warnbg); border-color: #f2d3a8; color: var(--warn); }
  .banner h3 { margin: 0 0 4px; font-size: 1.1rem; }
  .banner p { margin: 0; font-size: 0.92rem; color: var(--ink); }
  .stats { display: grid; grid-template-columns: repeat(4, 1fr); gap: 8px; margin-bottom: 14px; }
  .stat { background: #f8faf8; border: 1px solid var(--line); border-radius: 10px; padding: 10px; text-align: center; }
  .stat b { display: block; font-size: 1.25rem; }
  .stat span { font-size: 0.82rem; color: var(--muted); }
  .preview { width: 100%; border-radius: 10px; border: 1px solid var(--line); display: block; margin-bottom: 14px; }
  table { width: 100%; border-collapse: collapse; font-size: 0.9rem; }
  th, td { text-align: left; padding: 8px 10px; border-bottom: 1px solid var(--line); }
  th { color: var(--muted); font-weight: 600; font-size: 0.82rem; text-transform: uppercase; }
  .pill { display: inline-block; padding: 2px 8px; border-radius: 99px; font-size: 0.8rem; font-weight: 600; }
  .pill.empty { background: var(--badbg); color: var(--bad); }
  .pill.part { background: var(--okbg); color: var(--accent); }
  .hidden { display: none; }
</style>
</head>
<body>
<header>
  <div>
    <h1>KitCheck · Trợ lý kiểm khay linh kiện 2×3</h1>
    <div class="meta">Phân loại 4 lớp (empty / washer / nut / bolt) · Ngưỡng chốt trên val: __THRESHOLD__</div>
  </div>
  <div class="meta">Model: <b>__MODEL__</b></div>
</header>
<main>
  <section class="card">
    <h2>1. Chọn ảnh khay (tỉ lệ 3:2)</h2>
    <div class="group">
      <label class="title" for="fileInput">Tải ảnh từ máy</label>
      <input id="fileInput" type="file" accept="image/*">
    </div>
    <div class="group">
      <label class="title">Hoặc dùng ảnh mẫu (từ tập validation)</label>
      <div class="samples" id="samples"></div>
    </div>
    <div class="group">
      <label class="title">2. Chế độ kiểm tra</label>
      <label style="display:flex;gap:8px;align-items:center;font-size:0.9rem;">
        <input type="checkbox" id="useRecipe"> Kiểm tra đúng định mức bộ (tổng 6 ô)
      </label>
      <div id="recipeBox" class="recipe-grid hidden">
        <div><label style="font-size:0.8rem">washer</label><input id="rw" type="number" min="0" max="6" value="2"></div>
        <div><label style="font-size:0.8rem">nut</label><input id="rn" type="number" min="0" max="6" value="2"></div>
        <div><label style="font-size:0.8rem">bolt</label><input id="rb" type="number" min="0" max="6" value="2"></div>
      </div>
    </div>
    <button class="btn primary" id="runBtn" type="button">Kiểm tra khay</button>
    <p id="errMsg" style="color:var(--bad);font-size:0.88rem;margin:10px 0 0"></p>
  </section>
  <section class="card">
    <h2>Kết quả phân tích</h2>
    <div id="emptyState" style="color:var(--muted);padding:24px 0">Chọn một ảnh mẫu hoặc tải ảnh khay lên để xem kết quả kiểm kê và quyết định bàn giao.</div>
    <div id="resultBox" class="hidden">
      <div id="banner" class="banner"><h3 id="headline"></h3><p id="detail"></p></div>
      <div class="stats" id="stats"></div>
      <img id="preview" class="preview" alt="Ảnh kết quả KitCheck">
      <table>
        <thead><tr><th>Ô</th><th>Dự đoán</th><th>Xác suất trống</th><th>Độ tin cậy lớp</th></tr></thead>
        <tbody id="slotRows"></tbody>
      </table>
    </div>
  </section>
</main>
<script>
let selectedSample = null;
const el = id => document.getElementById(id);

async function loadSamples() {
  const res = await fetch("/api/samples");
  const items = await res.json();
  const box = el("samples");
  items.forEach((s, i) => {
    const b = document.createElement("button");
    b.type = "button"; b.className = "btn"; b.textContent = s.label;
    b.onclick = () => { selectedSample = s.path; el("fileInput").value = ""; inspect(); };
    box.appendChild(b);
    if (i === 0) selectedSample = s.path;
  });
}

el("useRecipe").onchange = () => el("recipeBox").classList.toggle("hidden", !el("useRecipe").checked);
el("fileInput").onchange = () => { if (el("fileInput").files.length) { selectedSample = null; inspect(); } };
el("runBtn").onclick = inspect;

async function inspect() {
  el("errMsg").textContent = "";
  const form = new FormData();
  if (el("fileInput").files.length) {
    form.append("file", el("fileInput").files[0]);
  } else if (selectedSample) {
    form.append("sample_path", selectedSample);
  } else {
    el("errMsg").textContent = "Hãy chọn một ảnh."; return;
  }
  if (el("useRecipe").checked) {
    form.append("recipe", `washer=${el("rw").value},nut=${el("rn").value},bolt=${el("rb").value}`);
  }
  const res = await fetch("/api/inspect", { method: "POST", body: form });
  const data = await res.json();
  if (!res.ok) { el("errMsg").textContent = data.detail || "Lỗi kiểm tra ảnh."; return; }

  el("emptyState").classList.add("hidden");
  el("resultBox").classList.remove("hidden");
  const banner = el("banner");
  banner.className = "banner " + data.status;
  el("headline").textContent = data.headline;
  el("detail").textContent = `${data.detail} (Thời gian suy luận: ${data.latency_ms} ms)`;

  const c = data.counts;
  el("stats").innerHTML = [
    ["washer", c.washer], ["nut", c.nut], ["bolt", c.bolt], ["empty", c.empty]
  ].map(([k, v]) => `<div class="stat"><b>${v}</b><span>${k}</span></div>`).join("");

  el("preview").src = data.annotated_image;
  el("slotRows").innerHTML = data.readings.map(r => `
    <tr>
      <td><b>${r.slot}</b></td>
      <td><span class="pill ${r.predicted_empty ? "empty" : "part"}">${r.predicted_class}</span></td>
      <td>${r.empty_score.toFixed(3)}</td>
      <td>${r.confidence.toFixed(3)}</td>
    </tr>`).join("");
}

loadSamples();
</script>
</body>
</html>
"""


def create_app(model_path: Path = DEFAULT_MODEL) -> FastAPI:
    """Create and configure the KitCheck FastAPI application."""
    app = FastAPI(title="KitCheck · 2D Perception Vision App")
    state: dict = {"checkpoint": None}

    def get_checkpoint() -> dict:
        if state["checkpoint"] is None:
            state["checkpoint"] = load_model(model_path)
        return state["checkpoint"]

    @app.get("/", response_class=HTMLResponse)
    def index() -> HTMLResponse:
        ckpt = get_checkpoint()
        html = HTML_PAGE.replace("__MODEL__", str(ckpt.get("model_name", "KitCNN")))
        html = html.replace("__THRESHOLD__", f"{float(ckpt['threshold']):.2f}")
        return HTMLResponse(html)

    @app.get("/api/samples")
    def list_samples() -> JSONResponse:
        items = [
            {"label": label, "path": rel}
            for label, rel in SAMPLE_TRAYS
            if (ROOT / rel).exists()
        ]
        return JSONResponse(items)

    @app.post("/api/inspect")
    async def api_inspect(
        file: UploadFile | None = File(default=None),
        sample_path: str | None = Form(default=None),
        recipe: str | None = Form(default=None),
    ) -> JSONResponse:
        try:
            parsed_recipe = parse_recipe(recipe)
            if file is not None:
                raw = await file.read()
                with Image.open(io.BytesIO(raw)) as src:
                    tray = prepare_tray(src)
            elif sample_path:
                allowed = {rel for _, rel in SAMPLE_TRAYS}
                if sample_path not in allowed:
                    raise ValueError("Ảnh mẫu không hợp lệ.")
                with Image.open(ROOT / sample_path) as src:
                    tray = prepare_tray(src)
            else:
                raise ValueError("Cần tải ảnh lên hoặc chọn một ảnh mẫu.")

            ckpt = get_checkpoint()
            result = evaluate_tray(tray, ckpt, parsed_recipe)
            buf = io.BytesIO()
            annotate(tray, result).save(buf, format="PNG")
            encoded = base64.b64encode(buf.getvalue()).decode("ascii")
            result["annotated_image"] = f"data:image/png;base64,{encoded}"
            return JSONResponse(result)
        except (OSError, ValueError) as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return app


app = create_app()
