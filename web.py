import shutil
import tempfile
from pathlib import Path
from fastapi import FastAPI, UploadFile, File, HTTPException
from fastapi.responses import HTMLResponse

DOCS_DIR = "./docs"

app = FastAPI(title="RAG Bot - Document Manager")

HTML_TEMPLATE = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>RAG Bot - Document Manager</title>
    <style>
        * {{ box-sizing: border-box; margin: 0; padding: 0; }}
        body {{
            font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
            background: #f0f2f5;
            color: #333;
            padding: 40px 20px;
        }}
        .container {{ max-width: 800px; margin: 0 auto; }}
        h1 {{ font-size: 1.6rem; font-weight: 600; margin-bottom: 4px; }}
        .subtitle {{ color: #666; margin-bottom: 32px; font-size: 0.9rem; }}
        .card {{
            background: white;
            border-radius: 10px;
            padding: 28px;
            margin-bottom: 24px;
            box-shadow: 0 1px 4px rgba(0,0,0,0.08);
        }}
        h2 {{ font-size: 1rem; font-weight: 600; margin-bottom: 18px; color: #444; text-transform: uppercase; letter-spacing: 0.05em; }}
        .drop-zone {{
            border: 2px dashed #ccd0d5;
            border-radius: 8px;
            padding: 40px;
            text-align: center;
            cursor: pointer;
            transition: border-color 0.2s, background 0.2s;
        }}
        .drop-zone:hover, .drop-zone.dragover {{
            border-color: #0088cc;
            background: #f0f8ff;
        }}
        .drop-zone p {{ color: #666; margin-bottom: 14px; font-size: 0.95rem; }}
        .btn {{
            background: #0088cc;
            color: white;
            padding: 10px 22px;
            border: none;
            border-radius: 6px;
            cursor: pointer;
            font-size: 0.9rem;
            font-weight: 500;
            transition: background 0.2s;
        }}
        .btn:hover {{ background: #0077bb; }}
        #fileInput {{ display: none; }}
        #fileName {{ margin-top: 12px; font-size: 0.85rem; color: #0088cc; font-weight: 500; }}
        .status {{
            margin-top: 14px;
            padding: 10px 14px;
            border-radius: 6px;
            font-size: 0.9rem;
            display: none;
        }}
        .success {{ background: #d4edda; color: #155724; display: block; }}
        .error   {{ background: #f8d7da; color: #721c24; display: block; }}
        .info    {{ background: #d1ecf1; color: #0c5460; display: block; }}
        table {{ width: 100%; border-collapse: collapse; }}
        th {{
            text-align: left;
            padding: 10px 12px;
            font-size: 0.8rem;
            font-weight: 600;
            color: #888;
            text-transform: uppercase;
            letter-spacing: 0.04em;
            border-bottom: 1px solid #eee;
        }}
        td {{ padding: 12px; font-size: 0.9rem; border-bottom: 1px solid #f5f5f5; }}
        tr:last-child td {{ border-bottom: none; }}
        .empty {{ color: #999; font-size: 0.9rem; text-align: center; padding: 24px; }}
        .badge {{
            background: #e8f5e9;
            color: #2e7d32;
            padding: 2px 8px;
            border-radius: 12px;
            font-size: 0.78rem;
            font-weight: 500;
        }}
        .progress-wrap {{
            margin-top: 14px;
            background: #e9ecef;
            border-radius: 6px;
            height: 10px;
            display: none;
            overflow: hidden;
        }}
        .progress-bar {{
            height: 100%;
            width: 0%;
            background: #0088cc;
            border-radius: 6px;
            transition: width 0.2s ease;
        }}
        .progress-label {{
            margin-top: 6px;
            font-size: 0.82rem;
            color: #555;
            display: none;
            text-align: right;
        }}
    </style>
</head>
<body>
<div class="container">
    <h1>RAG Bot - Document Manager</h1>
    <p class="subtitle">Upload specification documents. They will be automatically ingested into the knowledge base.</p>

    <div class="card">
        <h2>Upload Document</h2>
        <div class="drop-zone" id="dropZone">
            <p>Drag and drop a PDF here, or click to select</p>
            <button class="btn" onclick="document.getElementById('fileInput').click()">Select PDF</button>
            <input type="file" id="fileInput" accept=".pdf">
            <div id="fileName"></div>
        </div>
        <div class="progress-wrap" id="progressWrap">
            <div class="progress-bar" id="progressBar"></div>
        </div>
        <div class="progress-label" id="progressLabel"></div>
        <div id="status" class="status"></div>
    </div>

    <div class="card">
        <h2>Loaded Documents ({doc_count})</h2>
        {doc_table}
    </div>
</div>

<script>
    const dropZone = document.getElementById('dropZone');
    const fileInput = document.getElementById('fileInput');
    const fileNameEl = document.getElementById('fileName');
    const statusEl = document.getElementById('status');
    let selectedFile = null;

    dropZone.addEventListener('dragover', e => {{ e.preventDefault(); dropZone.classList.add('dragover'); }});
    dropZone.addEventListener('dragleave', () => dropZone.classList.remove('dragover'));
    dropZone.addEventListener('drop', e => {{
        e.preventDefault();
        dropZone.classList.remove('dragover');
        const file = e.dataTransfer.files[0];
        if (file) setFile(file);
    }});
    fileInput.addEventListener('change', () => {{ if (fileInput.files[0]) setFile(fileInput.files[0]); }});

    function setFile(file) {{
        selectedFile = file;
        fileNameEl.textContent = file.name;
        uploadFile(file);
    }}

    function uploadFile(file) {{
        const progressWrap = document.getElementById('progressWrap');
        const progressBar = document.getElementById('progressBar');
        const progressLabel = document.getElementById('progressLabel');

        statusEl.className = 'status info';
        statusEl.textContent = 'Uploading ' + file.name + '...';
        progressWrap.style.display = 'block';
        progressLabel.style.display = 'block';
        progressBar.style.width = '0%';

        const formData = new FormData();
        formData.append('file', file);

        const xhr = new XMLHttpRequest();

        xhr.upload.addEventListener('progress', e => {{
            if (e.lengthComputable) {{
                const pct = Math.round((e.loaded / e.total) * 100);
                const loaded = (e.loaded / 1024 / 1024).toFixed(1);
                const total = (e.total / 1024 / 1024).toFixed(1);
                progressBar.style.width = pct + '%';
                progressLabel.textContent = loaded + ' MB / ' + total + ' MB (' + pct + '%)';
            }}
        }});

        xhr.upload.addEventListener('load', () => {{
            progressBar.style.width = '100%';
            progressLabel.textContent = 'Upload complete. Ingesting into knowledge base...';
            statusEl.textContent = 'Upload complete. Ingesting into knowledge base — this may take a few minutes for large files...';
        }});

        xhr.addEventListener('load', () => {{
            const data = JSON.parse(xhr.responseText);
            if (xhr.status >= 200 && xhr.status < 300) {{
                progressWrap.style.display = 'none';
                progressLabel.style.display = 'none';
                statusEl.className = 'status success';
                statusEl.textContent = data.message;
                setTimeout(() => location.reload(), 2500);
            }} else {{
                progressWrap.style.display = 'none';
                progressLabel.style.display = 'none';
                statusEl.className = 'status error';
                statusEl.textContent = data.detail || 'Upload failed.';
            }}
        }});

        xhr.addEventListener('error', () => {{
            progressWrap.style.display = 'none';
            progressLabel.style.display = 'none';
            statusEl.className = 'status error';
            statusEl.textContent = 'Upload failed. Please try again.';
        }});

        xhr.open('POST', '/upload');
        xhr.send(formData);
    }}
</script>
</body>
</html>"""


def render_doc_table(docs: list[Path]) -> tuple[str, int]:
    if not docs:
        return '<p class="empty">No documents loaded yet.</p>', 0
    rows = "".join(
        f"<tr><td>{d.name}</td>"
        f"<td>{round(d.stat().st_size / 1024 / 1024, 2)} MB</td>"
        f'<td><span class="badge">Loaded</span></td></tr>'
        for d in docs
    )
    table = f"<table><thead><tr><th>Document</th><th>Size</th><th>Status</th></tr></thead><tbody>{rows}</tbody></table>"
    return table, len(docs)


@app.get("/", response_class=HTMLResponse)
async def index():
    docs = sorted(Path(DOCS_DIR).glob("*.pdf"))
    doc_table, doc_count = render_doc_table(docs)
    return HTML_TEMPLATE.format(doc_table=doc_table, doc_count=doc_count)


@app.get("/documents")
async def list_documents():
    docs = sorted(Path(DOCS_DIR).glob("*.pdf"))
    return [{"name": d.name, "size_mb": round(d.stat().st_size / 1024 / 1024, 2)} for d in docs]


@app.post("/upload")
async def upload_document(file: UploadFile = File(...)):
    if not file.filename.lower().endswith(".pdf"):
        raise HTTPException(status_code=400, detail="Only PDF files are supported.")

    Path(DOCS_DIR).mkdir(exist_ok=True)
    dest = Path(DOCS_DIR) / file.filename

    if dest.exists():
        raise HTTPException(status_code=409, detail=f"'{file.filename}' already exists.")

    # Write to temp file first, then move atomically so the watcher sees a complete file
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp:
        shutil.copyfileobj(file.file, tmp)
        tmp_path = tmp.name

    shutil.move(tmp_path, str(dest))

    return {"message": f"'{file.filename}' uploaded successfully. Ingestion has started in the background."}
