# Quick startup script - sets API key and runs the app
# Usage: .\start_app.ps1

# Set API key for this session
$env:GOOGLE_API_KEY = "AIzaSyASiUC3dG-xhrDCExAYMlFM5-JOReneDSU"

Write-Host "✅ API Key configured!" -ForegroundColor Green
Write-Host ""
Write-Host "🚀 Starting Prescription Analyzer..." -ForegroundColor Cyan
Write-Host ""

# Run the app
.\.venv\Scripts\python main.py

