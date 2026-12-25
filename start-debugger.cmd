@echo off
rem Double-click to open the RAG debugger. Needs uv: https://docs.astral.sh/uv/
cd /d "%~dp0"
where uv >nul 2>nul || (
  echo Install uv first. In PowerShell:  winget install --id=astral-sh.uv -e
  echo Then close this window and start again.
  pause
  exit /b 1
)
if not exist data\ingest\slice-1000\chunks.jsonl (
  if not exist "%USERPROFILE%\Downloads\slice-1000.tar.gz" (
    echo Save slice-1000.tar.gz in your Downloads folder, then start again.
    pause
    exit /b 1
  )
  echo Unpacking the parsed documents...
  if not exist data\ingest mkdir data\ingest
  tar -xzf "%USERPROFILE%\Downloads\slice-1000.tar.gz" -C data\ingest
)
if not exist .env copy .env.example .env >nul
uv run --no-default-groups rag-debug
pause
