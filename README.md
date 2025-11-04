# Prescription Analyzer

A modern desktop application to analyze and understand prescriptions using AI-powered extraction.

## Features

- 📸 Upload prescription images (PNG, JPG, PDF)
- 🤖 AI-powered extraction using Google Gemini API
- 👥 Role-based views (Patient, Pharmacist, Doctor)
- 🌐 Multi-language support (English, Hindi, Marathi, Tamil)
- 📊 Structured information display
- 💊 Generic alternatives lookup
- 🔊 Voice summary (placeholder)

## Installation

1. **Clone or download this repository**

2. **Create virtual environment:**
   ```powershell
   python -m venv .venv
   .\.venv\Scripts\activate
   ```

3. **Install dependencies:**
   ```powershell
   pip install -r requirements.txt
   ```

4. **Set up Gemini API (Optional):**
   - Get API key from: https://aistudio.google.com/app/apikey
   - Set environment variable:
     ```powershell
     $env:GOOGLE_API_KEY="your-api-key-here"
     ```
   - Or use the helper script: `.\set_key.ps1`

## Usage

### Quick Start

```powershell
# Option 1: Use startup script (sets API key automatically)
.\start_app.ps1

# Option 2: Manual
.\set_key.ps1  # Set API key
.\.venv\Scripts\python main.py
```

### Steps

1. Select your role (Patient, Pharmacist, or Doctor)
2. Upload a prescription image or PDF
3. Click "Analyze Prescription"
4. View extracted information
5. Change language if needed
6. View summary or play voice summary

## API Key Setup

The app works without an API key (uses mock data), but for real extraction:

1. Get your API key from [Google AI Studio](https://aistudio.google.com/app/apikey)
2. Set it in PowerShell:
   ```powershell
   $env:GOOGLE_API_KEY="your-api-key-here"
   ```
3. Or use: `.\set_key.ps1`

**Note:** Free tier has quota limits. The app automatically falls back to mock data if quota is exceeded.

## Project Structure

```
prescription-analyzer/
├── main.py              # Main application UI
├── backend.py           # Backend logic and API integration
├── requirements.txt     # Python dependencies
├── start_app.ps1        # Quick startup script
├── set_key.ps1          # API key setup helper
└── assets/              # UI assets
```

## Requirements

- Python 3.8+
- CustomTkinter
- Pandas, NumPy
- Google Generative AI (optional, for Gemini API)

## License

This project is for educational/demonstration purposes.

## Disclaimer

This system provides only informational summaries. Please consult a licensed doctor for medical advice.

