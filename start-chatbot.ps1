# Starts the website chatbot on this PC. Keep this window open; Ctrl+C stops it.
Set-Location $PSScriptRoot
if (-not (Test-Path .venv)) { python -m venv .venv }
.\.venv\Scripts\python.exe -m pip install -q --disable-pip-version-check -r requirements-api.txt
# The bot answers from the public profile plus your own text. Anything in them can be asked by any
# visitor; rag\guardrails.py drops private lines. data\knowledge.txt (made from your PDF, safe to
# edit) is used when it exists, otherwise the PDFs in data\.
if (Test-Path data\site) { Remove-Item data\site -Recurse -Force }
New-Item -ItemType Directory data\site | Out-Null
$own = if (Test-Path data\knowledge.txt) { "data\knowledge.txt" } else { "data\*.pdf" }
Copy-Item data_public\about.md, $own data\site
$env:DATA_DIR = "$PSScriptRoot\data\site"
$env:INDEX_DIR = "$PSScriptRoot\storage_public"
$env:ALLOWED_ORIGINS = "https://www.akshat-gupta.in,https://akshat-gupta.in"
try { Invoke-RestMethod http://localhost:11434/api/version | Out-Null }
catch { Write-Host "Ollama is not running. Open the Ollama app and try again."; exit 1 }
.\.venv\Scripts\python.exe ingest.py
.\.venv\Scripts\python.exe -m uvicorn api:app --host 127.0.0.1 --port 8765
