from __future__ import annotations

import json
import os
import re
import time
from dataclasses import dataclass
from typing import Any, Dict, List, Optional, Tuple

# Optional: requests is not required; if unavailable we fall back to static data
try:  # pragma: no cover
    import requests  # type: ignore
except Exception:  # pragma: no cover
    requests = None  # type: ignore

try:  # pragma: no cover
    import google.generativeai as genai  # type: ignore
except Exception:  # pragma: no cover
    genai = None  # type: ignore
import numpy as np  # type: ignore
import pandas as pd  # type: ignore


# ---------------------------- Configuration & Mock Data ---------------------------- #
@dataclass
class APIConfig:
    ocr_endpoint: str = "https://mock-ocr.example.com/analyze"
    nlp_endpoint: str = "https://mock-nlp.example.com/parse"
    timeout_seconds: int = 8
    gemini_model: str = "gemini-2.0-flash"  # Supports images and PDFs, newer model


MOCK_OCR_RESPONSE: Dict[str, Any] = {
    "documentId": "doc_123",
    "patient": {
        "name": "John Doe",
        "age": 34,
        "id": "P-00123",
    },
    "diagnosis": {
        "disease": "Viral fever",
        "stage": "Early",
        "notes": "Suspected based on symptoms."
    },
    "medications": [
        {"name": "Paracetamol", "dosage": "500 mg", "frequency": "2x daily", "purpose": "Fever, pain"},
        {"name": "Ibuprofen", "dosage": "200 mg", "frequency": "1x daily (post-meal)", "purpose": "Inflammation, pain"},
    ],
}


GENERIC_ALTERNATIVES_DB: Dict[str, List[str]] = {
    "Paracetamol": ["Acetaminophen 500mg", "PCM 500"],
    "Ibuprofen": ["Ibu 200", "Brufen 200"],
}

# Medication to Condition/Disease mapping for inference
MEDICATION_TO_CONDITION: Dict[str, Dict[str, Any]] = {
    "betaloc": {"disease": "Hypertension/High Blood Pressure", "stage": "Mild to Moderate", "purpose": "Heart rate control, blood pressure management"},
    "metoprolol": {"disease": "Hypertension/High Blood Pressure", "stage": "Mild to Moderate", "purpose": "Heart rate control, blood pressure management"},
    "dorzolamidum": {"disease": "Glaucoma", "stage": "Elevated intraocular pressure", "purpose": "Reduce eye pressure"},
    "dorzolamide": {"disease": "Glaucoma", "stage": "Elevated intraocular pressure", "purpose": "Reduce eye pressure"},
    "cimetidine": {"disease": "Gastric Ulcer/GERD", "stage": "Acid reflux disorder", "purpose": "Reduce stomach acid"},
    "oxprelol": {"disease": "Hypertension/Arrhythmia", "stage": "Mild to Moderate", "purpose": "Heart rate control"},
    "oxprenolol": {"disease": "Hypertension/Arrhythmia", "stage": "Mild to Moderate", "purpose": "Heart rate control"},
    "paracetamol": {"disease": "Fever/Pain", "stage": "Symptomatic treatment", "purpose": "Fever reduction, pain relief"},
    "acetaminophen": {"disease": "Fever/Pain", "stage": "Symptomatic treatment", "purpose": "Fever reduction, pain relief"},
    "ibuprofen": {"disease": "Inflammation/Pain", "stage": "Inflammatory condition", "purpose": "Anti-inflammatory, pain relief"},
    "aspirin": {"disease": "Cardiovascular protection", "stage": "Preventive", "purpose": "Blood thinning, heart protection"},
    "amoxicillin": {"disease": "Bacterial Infection", "stage": "Bacterial infection", "purpose": "Antibiotic treatment"},
    "penicillin": {"disease": "Bacterial Infection", "stage": "Bacterial infection", "purpose": "Antibiotic treatment"},
}


class BackendError(Exception):
    pass


class FileTypeNotSupported(BackendError):
    pass


class APIRequestError(BackendError):
    pass


def _safe_str(value: Any) -> str:
    return "" if value is None or (isinstance(value, float) and np.isnan(value)) else str(value)


class PrescriptionBackend:
    """
    Controller for prescription/report processing. Designed for simple, synchronous
    use from a Tkinter UI via direct method calls. No real OCR/NLP; returns
    deterministic, mock results suitable for UI development and testing.
    """

    def __init__(self, api_config: Optional[APIConfig] = None) -> None:
        self.api_config = api_config or APIConfig()
        self._last_file_path: Optional[str] = None
        self._raw_response: Optional[Dict[str, Any]] = None
        self._med_df: Optional[pd.DataFrame] = None
        self._diagnosis_df: Optional[pd.DataFrame] = None
        self._role_output: Optional[Dict[str, Any]] = None

    # ---------------------------- Public API ---------------------------- #
    def upload_file(self, path: str) -> Dict[str, Any]:
        """
        Validate file path and simulate an OCR+NLP request.
        Returns parsed JSON (dict) representing extracted content.
        """
        try:
            self._validate_file(path)
        except Exception as exc:  # pragma: no cover
            raise BackendError(f"Invalid file: {exc}") from exc

        # Simulate network delay
        time.sleep(0.1)

        # Prefer Gemini if API key and library available
        if self._can_use_gemini():
            try:
                payload = self._gemini_extract(path)
            except APIRequestError as exc:
                error_msg = str(exc).lower()
                if "quota" in error_msg or "429" in error_msg:
                    # Quota exceeded - use mock data but could log/notify user
                    print(f"⚠️  Gemini API quota exceeded. Using mock data. Error: {exc}")
                else:
                    print(f"⚠️  Gemini API error. Using mock data. Error: {exc}")
                payload = json.loads(json.dumps(MOCK_OCR_RESPONSE))
            except Exception as exc:  # fall back to mock for any other error
                print(f"⚠️  Unexpected error with Gemini API. Using mock data. Error: {exc}")
                payload = json.loads(json.dumps(MOCK_OCR_RESPONSE))
        else:
            payload = json.loads(json.dumps(MOCK_OCR_RESPONSE))  # deep-copy static data

        self._raw_response = payload
        self._last_file_path = path
        self._build_dataframes(payload)
        return payload

    def process_data(self, data: Optional[Dict[str, Any]] = None, role: str = "Patient") -> Dict[str, Any]:
        """
        Create role-focused structured output.
        Returns a dict suitable for direct display by the UI.
        """
        source = data or self._raw_response
        if not source:
            raise BackendError("No data to process. Did you call upload_file()?")

        if self._med_df is None or self._diagnosis_df is None:
            self._build_dataframes(source)

        meds_df = self._med_df.copy() if self._med_df is not None else pd.DataFrame()
        diag_df = self._diagnosis_df.copy() if self._diagnosis_df is not None else pd.DataFrame()

        # Role views
        role_lower = (role or "").strip().lower()
        if role_lower == "pharmacist":
            output = self._view_for_pharmacist(meds_df, diag_df)
        elif role_lower == "doctor":
            output = self._view_for_doctor(meds_df, diag_df)
        else:
            output = self._view_for_patient(meds_df, diag_df)

        self._role_output = output
        return output

    def get_summary(self) -> str:
        """
        Returns a readable multi-line text summary from the last processed output.
        """
        if not self._role_output:
            return "No summary available. Please analyze a file first."

        parts: List[str] = []
        med_purpose = self._role_output.get("medicine_purpose", "")
        disease_stage = self._role_output.get("disease_stage", "")
        generic_alts = self._role_output.get("generic_alternatives", [])
        explanation = self._role_output.get("explanation", "")

        parts.append(f"Medicine Name & Purpose: {med_purpose}")
        parts.append(f"Disease & Stage: {disease_stage}")
        if generic_alts:
            parts.append("Generic Alternatives: " + ", ".join(generic_alts))
        if explanation:
            parts.append(f"Simple Explanation: {explanation}")

        # Pharmacist/Doctor extras
        extras = self._role_output.get("extras")
        if extras:
            parts.append("")
            parts.append(extras)

        return "\n".join(parts)

    def translate_summary(self, language: str) -> str:
        """
        Translate summary text including labels and content.
        """
        summary = self.get_summary()
        lang = (language or "English").lower()

        # Label translations
        label_translations = {
            "hindi": {
                "Medicine Name & Purpose": "दवा का नाम और उपयोग",
                "Disease & Stage": "रोग और चरण",
                "Generic Alternatives": "जेनेरिक विकल्प",
                "Simple Explanation": "सरल व्याख्या",
            },
            "marathi": {
                "Medicine Name & Purpose": "औषधाचे नाव आणि उपयोग",
                "Disease & Stage": "आजार आणि टप्पा",
                "Generic Alternatives": "जेनेरिक पर्याय",
                "Simple Explanation": "सोपे स्पष्टीकरण",
            },
            "tamil": {
                "Medicine Name & Purpose": "மருந்தின் பெயர் & பயன்பாடு",
                "Disease & Stage": "நோய் & நிலை",
                "Generic Alternatives": "சாதாரண மாற்றுகள்",
                "Simple Explanation": "எளிய விளக்கம்",
            },
        }
        
        # Content translations (medical terms and phrases)
        content_translations = {
            "hindi": {
                "Hypertension/High Blood Pressure": "उच्च रक्तचाप",
                "Mild to Moderate": "हल्का से मध्यम",
                "Glaucoma": "ग्लूकोमा",
                "Elevated intraocular pressure": "बढ़ा हुआ आंख का दबाव",
                "Gastric Ulcer/GERD": "गैस्ट्रिक अल्सर/जीईआरडी",
                "Acid reflux disorder": "एसिड रिफ्लक्स विकार",
                "Heart rate control": "हृदय गति नियंत्रण",
                "blood pressure management": "रक्तचाप प्रबंधन",
                "Reduce eye pressure": "आंख का दबाव कम करना",
                "Reduce stomach acid": "पेट के एसिड को कम करना",
                "Based on the medications prescribed, this appears to be for:": "निर्धारित दवाओं के आधार पर, यह इसके लिए प्रतीत होता है:",
                "Medications help with:": "दवाएं इसमें मदद करती हैं:",
            },
            "marathi": {
                "Hypertension/High Blood Pressure": "उच्च रक्तदाब",
                "Mild to Moderate": "हलका ते मध्यम",
                "Glaucoma": "ग्लुकोमा",
                "Elevated intraocular pressure": "वाढलेला नेत्रगोलक दाब",
                "Gastric Ulcer/GERD": "जठर अल्सर/जीईआरडी",
                "Acid reflux disorder": "आम्ल रिफ्लक्स विकार",
                "Heart rate control": "हृदय गती नियंत्रण",
                "blood pressure management": "रक्तदाब व्यवस्थापन",
                "Reduce eye pressure": "नेत्र दाब कमी करणे",
                "Reduce stomach acid": "जठर आम्ल कमी करणे",
                "Based on the medications prescribed, this appears to be for:": "निर्धारित औषधांच्या आधारे, हे यासाठी आहे:",
                "Medications help with:": "औषधे यामध्ये मदत करतात:",
            },
            "tamil": {
                "Hypertension/High Blood Pressure": "உயர் இரத்த அழுத்தம்",
                "Mild to Moderate": "சிறியது முதல் மிதமானது",
                "Glaucoma": "க்ளாக்கோமா",
                "Elevated intraocular pressure": "உயர்ந்த கண்ணுள் அழுத்தம்",
                "Gastric Ulcer/GERD": "வயிற்று புண்/ஜிஇஆர்டி",
                "Acid reflux disorder": "ஆமில பின்னோட்ட நோய்",
                "Heart rate control": "இதய வேகக் கட்டுப்பாடு",
                "blood pressure management": "இரத்த அழுத்த மேலாண்மை",
                "Reduce eye pressure": "கண் அழுத்தத்தை குறைத்தல்",
                "Reduce stomach acid": "வயிற்று அமிலத்தை குறைத்தல்",
                "Based on the medications prescribed, this appears to be for:": "நிர்ணயிக்கப்பட்ட மருந்துகளின் அடிப்படையில், இது இதற்காகத் தோன்றுகிறது:",
                "Medications help with:": "மருந்துகள் இதற்கு உதவுகின்றன:",
            },
        }

        label_mapping = label_translations.get(lang)
        content_mapping = content_translations.get(lang)
        
        if not label_mapping:
            return summary  # English/default

        # Translate labels
        for en, tr in label_mapping.items():
            summary = summary.replace(en, tr)
        
        # Translate content (longer phrases first to avoid partial matches)
        if content_mapping:
            # Sort by length descending to match longer phrases first
            sorted_phrases = sorted(content_mapping.items(), key=lambda x: len(x[0]), reverse=True)
            for en, tr in sorted_phrases:
                summary = summary.replace(en, tr)
        
        return summary
    
    def translate_content(self, content: str, language: str) -> str:
        """
        Translate content text (medications, disease info, etc.)
        """
        if not content or language.lower() == "english":
            return content
        
        lang = language.lower()
        
        content_translations = {
            "hindi": {
                "Hypertension/High Blood Pressure": "उच्च रक्तचाप",
                "Mild to Moderate": "हल्का से मध्यम",
                "Glaucoma": "ग्लूकोमा",
                "Elevated intraocular pressure": "बढ़ा हुआ आंख का दबाव",
                "Gastric Ulcer/GERD": "गैस्ट्रिक अल्सर/जीईआरडी",
                "Acid reflux disorder": "एसिड रिफ्लक्स विकार",
                "Heart rate control": "हृदय गति नियंत्रण",
                "blood pressure management": "रक्तचाप प्रबंधन",
                "Reduce eye pressure": "आंख का दबाव कम करना",
                "Reduce stomach acid": "पेट के एसिड को कम करना",
                "Based on the medications prescribed, this appears to be for:": "निर्धारित दवाओं के आधार पर, यह इसके लिए प्रतीत होता है:",
                "Medications help with:": "दवाएं इसमें मदद करती हैं:",
                "Prescribed with varying frequencies:": "विभिन्न आवृत्तियों के साथ निर्धारित:",
                "twice daily": "दिन में दो बार",
                "three times daily": "दिन में तीन बार",
                "once daily": "दिन में एक बार",
            },
            "marathi": {
                "Hypertension/High Blood Pressure": "उच्च रक्तदाब",
                "Mild to Moderate": "हलका ते मध्यम",
                "Glaucoma": "ग्लुकोमा",
                "Elevated intraocular pressure": "वाढलेला नेत्रगोलक दाब",
                "Gastric Ulcer/GERD": "जठर अल्सर/जीईआरडी",
                "Acid reflux disorder": "आम्ल रिफ्लक्स विकार",
                "Heart rate control": "हृदय गती नियंत्रण",
                "blood pressure management": "रक्तदाब व्यवस्थापन",
                "Reduce eye pressure": "नेत्र दाब कमी करणे",
                "Reduce stomach acid": "जठर आम्ल कमी करणे",
                "Based on the medications prescribed, this appears to be for:": "निर्धारित औषधांच्या आधारे, हे यासाठी आहे:",
                "Medications help with:": "औषधे यामध्ये मदत करतात:",
                "Prescribed with varying frequencies:": "विविध वारंवारता सह निर्धारित:",
                "twice daily": "दिवसातून दोनदा",
                "three times daily": "दिवसातून तीनदा",
                "once daily": "दिवसातून एकदा",
            },
            "tamil": {
                "Hypertension/High Blood Pressure": "உயர் இரத்த அழுத்தம்",
                "Mild to Moderate": "சிறியது முதல் மிதமானது",
                "Glaucoma": "க்ளாக்கோமா",
                "Elevated intraocular pressure": "உயர்ந்த கண்ணுள் அழுத்தம்",
                "Gastric Ulcer/GERD": "வயிற்று புண்/ஜிஇஆர்டி",
                "Acid reflux disorder": "ஆமில பின்னோட்ட நோய்",
                "Heart rate control": "இதய வேகக் கட்டுப்பாடு",
                "blood pressure management": "இரத்த அழுத்த மேலாண்மை",
                "Reduce eye pressure": "கண் அழுத்தத்தை குறைத்தல்",
                "Reduce stomach acid": "வயிற்று அமிலத்தை குறைத்தல்",
                "Based on the medications prescribed, this appears to be for:": "நிர்ணயிக்கப்பட்ட மருந்துகளின் அடிப்படையில், இது இதற்காகத் தோன்றுகிறது:",
                "Medications help with:": "மருந்துகள் இதற்கு உதவுகின்றன:",
                "Prescribed with varying frequencies:": "வெவ்வேறு அதிர்வெண்களுடன் நிர்ணயிக்கப்பட்டது:",
                "twice daily": "தினமும் இரண்டு முறை",
                "three times daily": "தினமும் மூன்று முறை",
                "once daily": "தினமும் ஒரு முறை",
            },
        }
        
        mapping = content_translations.get(lang)
        if not mapping:
            return content
        
        # Sort by length descending to match longer phrases first
        sorted_phrases = sorted(mapping.items(), key=lambda x: len(x[0]), reverse=True)
        result = content
        for en, tr in sorted_phrases:
            result = result.replace(en, tr)
        
        return result
    
    def get_translations(self, language: str) -> Dict[str, str]:
        """
        Get translation dictionary for all UI text elements.
        """
        lang = (language or "English").lower()
        
        translations = {
            "english": {
                "title": "Prescription Analyzer",
                "subtitle": "Easily understand your prescription and health report in a clear, simple way.",
                "role": "Role",
                "language": "Language",
                "upload_scan": "📸 Upload / Scan Prescription",
                "drag_drop": "📂 Drag & Drop File (Coming Soon)",
                "analyze": "Analyze Prescription",
                "extracted_info": "Extracted Information",
                "medicine_purpose": "Medicine Name & Purpose",
                "disease_stage": "Disease & Stage",
                "generic_alternatives": "Generic Alternatives",
                "simple_explanation": "Simple Explanation",
                "play_voice": "🔊 Play Voice Summary",
                "view_summary": "View Summary",
                "disclaimer": "This system provides only informational summaries. Please consult a licensed doctor for medical advice.",
                "no_file": "No file selected",
                "no_medication": "No medication information",
                "no_diagnosis": "No diagnosis information",
                "no_alternatives": "No generic alternatives available",
                "no_explanation": "No explanation available",
                "consult_pharmacist": "Consult pharmacist for generic alternatives",
            },
            "hindi": {
                "title": "प्रिस्क्रिप्शन विश्लेषक",
                "subtitle": "अपनी प्रिस्क्रिप्शन और स्वास्थ्य रिपोर्ट को स्पष्ट और सरल तरीके से समझें।",
                "role": "भूमिका",
                "language": "भाषा",
                "upload_scan": "📸 प्रिस्क्रिप्शन अपलोड / स्कैन करें",
                "drag_drop": "📂 फ़ाइल खींचें और छोड़ें (जल्द ही आ रहा है)",
                "analyze": "प्रिस्क्रिप्शन विश्लेषण करें",
                "extracted_info": "निकाली गई जानकारी",
                "medicine_purpose": "दवा का नाम और उपयोग",
                "disease_stage": "रोग और चरण",
                "generic_alternatives": "जेनेरिक विकल्प",
                "simple_explanation": "सरल व्याख्या",
                "play_voice": "🔊 आवाज सारांश चलाएं",
                "view_summary": "सारांश देखें",
                "disclaimer": "यह प्रणाली केवल सूचनात्मक सारांश प्रदान करती है। कृपया चिकित्सकीय सलाह के लिए एक लाइसेंस प्राप्त डॉक्टर से परामर्श करें।",
                "no_file": "कोई फ़ाइल चयनित नहीं",
                "no_medication": "कोई दवा जानकारी नहीं",
                "no_diagnosis": "कोई निदान जानकारी नहीं",
                "no_alternatives": "कोई जेनेरिक विकल्प उपलब्ध नहीं",
                "no_explanation": "कोई व्याख्या उपलब्ध नहीं",
                "consult_pharmacist": "जेनेरिक विकल्पों के लिए फार्मासिस्ट से परामर्श करें",
            },
            "marathi": {
                "title": "प्रिस्क्रिप्शन विश्लेषक",
                "subtitle": "तुमच्या प्रिस्क्रिप्शन आणि आरोग्य अहवालाला स्पष्ट आणि सोप्या पद्धतीने समजून घ्या.",
                "role": "भूमिका",
                "language": "भाषा",
                "upload_scan": "📸 प्रिस्क्रिप्शन अपलोड / स्कॅन करा",
                "drag_drop": "📂 फाइल ड्रॅग आणि ड्रॉप करा (लवकरच येणार)",
                "analyze": "प्रिस्क्रिप्शन विश्लेषण करा",
                "extracted_info": "काढलेली माहिती",
                "medicine_purpose": "औषधाचे नाव आणि उपयोग",
                "disease_stage": "आजार आणि टप्पा",
                "generic_alternatives": "जेनेरिक पर्याय",
                "simple_explanation": "सोपे स्पष्टीकरण",
                "play_voice": "🔊 आवाज सारांश प्ले करा",
                "view_summary": "सारांश पहा",
                "disclaimer": "ही प्रणाली केवल माहितीपूर्ण सारांश प्रदान करते. कृपया वैद्यकीय सल्ल्यासाठी लायसेंस प्राप्त डॉक्टरांचा सल्ला घ्या.",
                "no_file": "कोणतीही फाइल निवडलेली नाही",
                "no_medication": "कोणतीही औषध माहिती नाही",
                "no_diagnosis": "कोणतीही निदान माहिती नाही",
                "no_alternatives": "कोणतेही जेनेरिक पर्याय उपलब्ध नाहीत",
                "no_explanation": "कोणतेही स्पष्टीकरण उपलब्ध नाही",
                "consult_pharmacist": "जेनेरिक पर्यायांसाठी फार्मासिस्टचा सल्ला घ्या",
            },
            "tamil": {
                "title": "மருந்துச்சீட்டு பகுப்பாய்வி",
                "subtitle": "உங்கள் மருந்துச்சீட்டு மற்றும் சுகாதார அறிக்கையை தெளிவாகவும் எளிதாகவும் புரிந்து கொள்ளுங்கள்.",
                "role": "பாத்திரம்",
                "language": "மொழி",
                "upload_scan": "📸 மருந்துச்சீட்டு பதிவேற்றம் / ஸ்கேன்",
                "drag_drop": "📂 கோப்பை இழுத்து விடவும் (விரைவில் வரவிருக்கிறது)",
                "analyze": "மருந்துச்சீட்டை பகுப்பாய்வு செய்ய",
                "extracted_info": "பிரித்தெடுக்கப்பட்ட தகவல்",
                "medicine_purpose": "மருந்தின் பெயர் & பயன்பாடு",
                "disease_stage": "நோய் & நிலை",
                "generic_alternatives": "சாதாரண மாற்றுகள்",
                "simple_explanation": "எளிய விளக்கம்",
                "play_voice": "🔊 குரல் சுருக்கத்தை இயக்கவும்",
                "view_summary": "சுருக்கத்தைக் காண்க",
                "disclaimer": "இந்த அமைப்பு தகவல் சுருக்கங்களை மட்டுமே வழங்குகிறது. மருத்துவ ஆலோசனைக்கு உரிமம் பெற்ற மருத்துவரைக் கலந்தாலோசிக்கவும்.",
                "no_file": "எந்த கோப்பும் தேர்ந்தெடுக்கப்படவில்லை",
                "no_medication": "மருந்து தகவல் இல்லை",
                "no_diagnosis": "நோயறிதல் தகவல் இல்லை",
                "no_alternatives": "சாதாரண மாற்றுகள் எதுவும் இல்லை",
                "no_explanation": "விளக்கம் எதுவும் இல்லை",
                "consult_pharmacist": "சாதாரண மாற்றுகளுக்கு மருந்தகத்தாரைக் கலந்தாலோசிக்கவும்",
            },
        }
        
        return translations.get(lang, translations["english"])

    def voice_summary(self) -> str:
        """Placeholder: returns plain text that a future TTS module can speak."""
        return self.get_summary()

    def fetch_generic_alternatives(self) -> Dict[str, List[str]]:
        return json.loads(json.dumps(GENERIC_ALTERNATIVES_DB))

    # ---------------------------- Internals ---------------------------- #
    def _validate_file(self, path: str) -> None:
        if not isinstance(path, str) or not path:
            raise ValueError("Empty path provided")
        if not os.path.exists(path):
            raise FileNotFoundError(path)
        _, ext = os.path.splitext(path.lower())
        if ext not in {".png", ".jpg", ".jpeg", ".pdf"}:
            raise FileTypeNotSupported(f"Unsupported file type: {ext}")

    def _build_dataframes(self, payload: Dict[str, Any]) -> None:
        meds = payload.get("medications", [])
        if not isinstance(meds, list):
            meds = []
        
        # Normalize medication data - handle various field name variations
        normalized_meds = []
        for med in meds:
            if not isinstance(med, dict):
                continue
            normalized = {
                "name": _safe_str(med.get("name") or med.get("medicine") or med.get("medication") or ""),
                "dosage": _safe_str(med.get("dosage") or med.get("dose") or med.get("strength") or ""),
                "frequency": _safe_str(med.get("frequency") or med.get("freq") or med.get("schedule") or ""),
                "purpose": _safe_str(med.get("purpose") or med.get("indication") or med.get("use") or med.get("for") or ""),
            }
            # Only add if we have at least a name
            if normalized["name"]:
                normalized_meds.append(normalized)
        
        if normalized_meds:
            self._med_df = pd.DataFrame(normalized_meds)
        else:
            self._med_df = pd.DataFrame(columns=["name", "dosage", "frequency", "purpose"])
        
        self._med_df.replace({np.nan: None}, inplace=True)

        # Normalize diagnosis data
        diag = payload.get("diagnosis", {}) or {}
        if not isinstance(diag, dict):
            diag = {}
        normalized_diag = {
            "disease": _safe_str(diag.get("disease") or diag.get("condition") or diag.get("diagnosis") or ""),
            "stage": _safe_str(diag.get("stage") or diag.get("severity") or diag.get("status") or ""),
            "notes": _safe_str(diag.get("notes") or diag.get("note") or diag.get("comments") or ""),
        }
        self._diagnosis_df = pd.DataFrame([normalized_diag])
        self._diagnosis_df.replace({np.nan: None}, inplace=True)

    def _view_for_patient(self, meds_df: pd.DataFrame, diag_df: pd.DataFrame) -> Dict[str, Any]:
        # Combine all medications with proper formatting
        med_parts = []
        all_med_names = []
        if not meds_df.empty:
            for _, row in meds_df.iterrows():
                med_name = _safe_str(row.get("name", "")).strip()
                purpose = _safe_str(row.get("purpose", "")).strip()
                dosage = _safe_str(row.get("dosage", "")).strip()
                frequency = _safe_str(row.get("frequency", "")).strip()
                
                # Clean up medication name - remove extra numbers/characters that might be parsed incorrectly
                if med_name:
                    # Remove common OCR artifacts and prescription numbers
                    # Split by semicolon and take first part (usually the medicine name)
                    med_name = med_name.split(";")[0].strip()
                    # Remove parenthetical numbers that might be batch codes
                    # Remove patterns like "(160114", "(180", etc. at the start
                    med_name = re.sub(r'^\s*\(\d+', '', med_name)
                    # Remove trailing numbers and codes
                    med_name = re.sub(r'\s*\([^)]*\d+[^)]*\)\s*$', '', med_name)
                    med_name = med_name.strip()
                    
                    # If name still looks like it contains multiple medications, try to split
                    if ';' in med_name or len(med_name) > 50:
                        # Might be multiple medications combined - take first reasonable part
                        parts = re.split(r'[;\s]+', med_name)
                        # Take the first part that looks like a medicine name (not all numbers)
                        for part in parts:
                            part = part.strip()
                            if part and not part.isdigit() and len(part) > 2:
                                med_name = part
                                break
                    
                    if med_name and len(med_name) > 1:
                        all_med_names.append(med_name)
                        
                        # Build medication description
                        parts = [med_name]
                        if dosage:
                            parts.append(f"{dosage}")
                        if frequency:
                            parts.append(f"({frequency})")
                        if purpose:
                            parts.append(f"— {purpose}")
                        
                        med_desc = " ".join(parts)
                        med_parts.append(med_desc)
        
        medicine_purpose = "\n".join(med_parts) if med_parts else "No medications found"
        
        # Get diagnosis - first try extracted, then infer from medications
        disease = _safe_str(diag_df.get("disease").iloc[0]) if not diag_df.empty else ""
        stage = _safe_str(diag_df.get("stage").iloc[0]) if not diag_df.empty else ""
        
        # If no diagnosis extracted, infer from medications
        if not disease and all_med_names:
            inferred_conditions = []
            inferred_stages = []
            for med_name in all_med_names:
                med_lower = med_name.lower()
                # Try exact match first
                if med_lower in MEDICATION_TO_CONDITION:
                    condition_info = MEDICATION_TO_CONDITION[med_lower]
                    if condition_info.get("disease"):
                        inferred_conditions.append(condition_info["disease"])
                    if condition_info.get("stage"):
                        inferred_stages.append(condition_info["stage"])
                else:
                    # Try partial match
                    for med_key, condition_info in MEDICATION_TO_CONDITION.items():
                        if med_key in med_lower or med_lower in med_key:
                            if condition_info.get("disease"):
                                inferred_conditions.append(condition_info["disease"])
                            if condition_info.get("stage"):
                                inferred_stages.append(condition_info["stage"])
                            break
            
            # Use most common inferred condition
            if inferred_conditions:
                from collections import Counter
                condition_counts = Counter(inferred_conditions)
                disease = condition_counts.most_common(1)[0][0]
            
            if inferred_stages:
                from collections import Counter
                stage_counts = Counter(inferred_stages)
                stage = stage_counts.most_common(1)[0][0]
        
        # Format disease & stage
        if disease and stage:
            disease_stage = f"{disease} — {stage}"
        elif disease:
            disease_stage = disease
        elif stage:
            disease_stage = stage
        else:
            disease_stage = ""
        
        # Get generic alternatives for all medications - format as "Med Name: Alternative1, Alternative2"
        all_alts = []
        alternatives_by_med = {}
        for med_name in all_med_names:
            alts = self._alternatives_for(med_name)
            if alts:
                alternatives_by_med[med_name] = alts
                # Add alternatives to list
                for alt in alts:
                    if alt not in all_alts:  # Avoid duplicates
                        all_alts.append(alt)
        
        # Format alternatives nicely
        if alternatives_by_med:
            # If we have alternatives for multiple meds, show them grouped
            if len(alternatives_by_med) > 1:
                formatted_alts = []
                for med_name, alts_list in alternatives_by_med.items():
                    formatted_alts.append(f"{med_name}: {', '.join(alts_list)}")
                all_alts = formatted_alts
            else:
                # Just show the alternatives directly
                all_alts = list(alternatives_by_med.values())[0]
        
        # Generate explanation from actual medication purposes and inferred diagnosis
        explanation_parts = []
        
        if disease:
            explanation_parts.append(f"Based on the medications prescribed, this appears to be for: {disease}")
        
        if med_parts:
            purposes = [p.split("—")[-1].strip() if "—" in p else "" for p in med_parts]
            purposes = [p for p in purposes if p]
            
            # Also get purposes from medication database
            med_purposes = []
            for med_name in all_med_names:
                med_lower = med_name.lower()
                if med_lower in MEDICATION_TO_CONDITION:
                    med_purpose = MEDICATION_TO_CONDITION[med_lower].get("purpose", "")
                    if med_purpose and med_purpose not in med_purposes:
                        med_purposes.append(med_purpose)
            
            # Combine extracted and inferred purposes
            all_purposes = list(set(purposes + med_purposes))
            
            if all_purposes:
                explanation_parts.append(f"Medications help with: {', '.join(all_purposes)}")
            else:
                # Extract from frequency patterns
                freq_info = []
                for part in med_parts:
                    if "BID" in part or "twice" in part.lower():
                        freq_info.append("twice daily")
                    elif "TID" in part or "three" in part.lower():
                        freq_info.append("three times daily")
                    elif "QD" in part or "once" in part.lower():
                        freq_info.append("once daily")
                if freq_info:
                    explanation_parts.append(f"Prescribed with varying frequencies: {', '.join(set(freq_info))}")
        
        if explanation_parts:
            explanation = ". ".join(explanation_parts) + "."
        else:
            explanation = "These medications are prescribed to help manage your condition."
        
        # If no alternatives found, provide a helpful message
        if not all_alts:
            all_alts = ["Consult pharmacist for generic alternatives"]
        
        return {
            "medicine_purpose": medicine_purpose,
            "disease_stage": disease_stage,
            "generic_alternatives": all_alts,
            "explanation": explanation,
        }

    def _view_for_pharmacist(self, meds_df: pd.DataFrame, diag_df: pd.DataFrame) -> Dict[str, Any]:
        checks: List[str] = []
        # Simple, illustrative checks
        if not meds_df.empty:
            for _, row in meds_df.iterrows():
                freq = _safe_str(row.get("frequency"))
                if "daily" not in freq.lower() and "x" not in freq:
                    checks.append(f"Verify dosing frequency for {row.get('name')}")
        extras = "Pharmacist checks: " + (", ".join(checks) if checks else "All basic checks passed")

        base = self._view_for_patient(meds_df, diag_df)
        base["extras"] = extras
        return base

    def _view_for_doctor(self, meds_df: pd.DataFrame, diag_df: pd.DataFrame) -> Dict[str, Any]:
        med_rows = [
            f"{_safe_str(r.get('name'))} {_safe_str(r.get('dosage'))} — {_safe_str(r.get('frequency'))}"
            for _, r in meds_df.iterrows()
        ]
        disease = _safe_str(diag_df.get("disease").iloc[0]) if not diag_df.empty else ""
        stage = _safe_str(diag_df.get("stage").iloc[0]) if not diag_df.empty else ""
        history = diag_df.get("notes").iloc[0] if not diag_df.empty else ""
        extras = (
            "Doctor view:\n"
            f"- Medications: {', '.join([m for m in med_rows if m]) or 'None'}\n"
            f"- Notes: {_safe_str(history)}"
        )
        base = self._view_for_patient(meds_df, diag_df)
        base["disease_stage"] = f"{disease} — {stage}".strip(" —")
        base["extras"] = extras
        return base

    def _alternatives_for(self, med_name: str) -> List[str]:
        key = (med_name or "").strip()
        # Try exact match first
        if key in GENERIC_ALTERNATIVES_DB:
            return GENERIC_ALTERNATIVES_DB[key]
        # Try case-insensitive match
        key_lower = key.lower()
        for db_key, alts in GENERIC_ALTERNATIVES_DB.items():
            if db_key.lower() == key_lower:
                return alts
        # Try partial match (e.g., "Betaloc" might match "Metoprolol")
        # Common medication mappings - expanded database
        common_mappings = {
            "betaloc": ["Metoprolol", "Metoprolol tartrate", "Metoprolol succinate"],
            "metoprolol": ["Betaloc", "Lopressor", "Toprol"],
            "dorzolamidum": ["Dorzolamide", "Trusopt", "Cosopt"],
            "dorzolamide": ["Dorzolamidum", "Trusopt", "Cosopt"],
            "cimetidine": ["Tagamet", "Cimetidine HCl", "Cimetidine"],
            "oxprelol": ["Oxprenolol", "Oxprenolol HCl"],
            "oxprenolol": ["Oxprelol", "Oxprenolol HCl"],
            "paracetamol": ["Acetaminophen", "Tylenol", "PCM"],
            "acetaminophen": ["Paracetamol", "Tylenol", "PCM"],
            "ibuprofen": ["Advil", "Motrin", "Brufen"],
            "aspirin": ["Acetylsalicylic acid", "ASA", "Ecotrin"],
            "amoxicillin": ["Amoxicillin trihydrate", "Amoxil", "Trimox"],
            "penicillin": ["Penicillin G", "Penicillin V", "Benzylpenicillin"],
        }
        for med_key, alts in common_mappings.items():
            if med_key in key_lower:
                return alts
        return []

    # ---------------------------- Gemini Integration ---------------------------- #
    def _can_use_gemini(self) -> bool:
        api_key = os.environ.get("GOOGLE_API_KEY")
        return bool(api_key) and genai is not None

    def _gemini_extract(self, path: str) -> Dict[str, Any]:
        api_key = os.environ.get("GOOGLE_API_KEY")
        if not api_key or genai is None:
            raise APIRequestError("Gemini API not configured")

        genai.configure(api_key=api_key)
        model = genai.GenerativeModel(self.api_config.gemini_model)

        mime = self._guess_mime(path)
        prompt = self._gemini_prompt()
        
        try:
            # For images, use PIL Image; for PDFs, read bytes
            if mime.startswith("image/"):
                try:
                    from PIL import Image
                    img = Image.open(path)
                    resp = model.generate_content([prompt, img])
                except ImportError:
                    # Fallback: read as bytes
                    with open(path, "rb") as f:
                        img_data = f.read()
                    resp = model.generate_content([
                        {"mime_type": mime, "data": img_data},
                        prompt,
                    ])
            else:
                # For PDFs, read as bytes
                with open(path, "rb") as f:
                    file_data = f.read()
                resp = model.generate_content([
                    {"mime_type": mime, "data": file_data},
                    prompt,
                ])
        except Exception as exc:
            raise APIRequestError(f"Gemini request failed: {exc}") from exc

        # Extract text from response
        text = ""
        if hasattr(resp, "text"):
            text = resp.text
        elif hasattr(resp, "candidates") and resp.candidates:
            parts = resp.candidates[0].content.parts if hasattr(resp.candidates[0].content, "parts") else []
            for part in parts:
                if hasattr(part, "text"):
                    text += part.text
        
        if not text:
            raise APIRequestError("Empty response from Gemini")
        
        # Try to locate JSON in the response
        data = self._parse_json_from_text(text)
        if not data:
            raise APIRequestError("Unable to parse JSON from Gemini response")
        
        # Debug: Print what we got (can be removed in production)
        import json as json_mod
        print(f"🔍 Extracted data structure: {json_mod.dumps(data, indent=2)[:500]}...")
        
        return data

    def _gemini_prompt(self) -> str:
        return (
            "You are a medical document parser. Analyze this prescription/health report image carefully.\n"
            "Extract ALL visible information including:\n"
            "- Patient details (name, age, ID if visible)\n"
            "- Diagnosis/condition (disease name, stage, severity if mentioned)\n"
            "- ALL medications listed (name, dosage, frequency, purpose/indication)\n"
            "\n"
            "Return ONLY valid JSON (no markdown, no explanations) with this exact structure:\n"
            "{\n"
            '  "patient": {"name": "...", "age": ..., "id": "..."},\n'
            '  "diagnosis": {"disease": "...", "stage": "...", "notes": "..."},\n'
            '  "medications": [\n'
            '    {"name": "...", "dosage": "...", "frequency": "...", "purpose": "..."},\n'
            '    {"name": "...", "dosage": "...", "frequency": "...", "purpose": "..."}\n'
            "  ]\n"
            "}\n"
            "\n"
            "CRITICAL RULES:\n"
            "- Each medication should be a SEPARATE object in the medications array\n"
            "- Do NOT combine multiple medications into one name field\n"
            "- Extract medication names CLEANLY - only the actual medicine name (e.g., 'Betaloc', 'Paracetamol'), not prescription numbers or batch codes\n"
            "- For 'name': Extract ONLY the medicine brand/generic name, separate from dosage numbers\n"
            "- For 'dosage': Extract strength/amount (e.g., '50mg', '500mg', '10ml')\n"
            "- For 'frequency': Extract how often to take (e.g., 'twice daily', '1x daily', 'as needed', 'BID', 'TID', 'QD')\n"
            "- For 'purpose': Extract what it's for (e.g., 'hypertension', 'pain relief', 'fever', 'glaucoma')\n"
            "- For 'disease': Extract the condition/diagnosis being treated. Look for:\n"
            "  * Words like 'diagnosis', 'condition', 'suffering from', 'treated for'\n"
            "  * Disease names mentioned anywhere on the prescription\n"
            "  * Medical conditions listed explicitly\n"
            "  * If diagnosis is mentioned, extract it even if abbreviated\n"
            "- If you see multiple medications, create separate entries for EACH one\n"
            "- If diagnosis/disease is NOT visible on the prescription, use empty string \"\" for disease field\n"
            "- If any field is truly missing or unclear, use empty string \"\"\n"
            "\n"
            "Example of CORRECT format:\n"
            '{"diagnosis": {"disease": "Hypertension", "stage": "Mild", "notes": ""}, "medications": [{"name": "Betaloc", "dosage": "50mg", "frequency": "twice daily", "purpose": "hypertension"}, {"name": "Paracetamol", "dosage": "500mg", "frequency": "as needed", "purpose": "fever"}]}\n'
            "\n"
            "Return ONLY the JSON object, no other text."
        )

    def _parse_json_from_text(self, text: str) -> Dict[str, Any]:
        txt = text.strip()
        # Strip markdown fences if present
        if txt.startswith("```"):
            first = txt.find("\n")
            if first != -1:
                txt = txt[first + 1 :]
        if txt.startswith("```") and txt.endswith("```"):
            txt = txt[3:-3]
        try:
            return json.loads(txt)
        except Exception:
            # Try to find the first and last braces
            try:
                start = txt.find("{")
                end = txt.rfind("}")
                if start != -1 and end != -1 and end > start:
                    return json.loads(txt[start : end + 1])
            except Exception:
                pass
        return {}

    def _guess_mime(self, path: str) -> str:
        ext = os.path.splitext(path.lower())[1]
        if ext in (".png",):
            return "image/png"
        if ext in (".jpg", ".jpeg"):
            return "image/jpeg"
        if ext == ".pdf":
            return "application/pdf"
        return "application/octet-stream"


# ---------------------------- Tkinter Integration Notes ---------------------------- #
"""
Frontend usage example (inside your Tkinter code):

from backend import PrescriptionBackend

backend = PrescriptionBackend()

# When user selects a file:
try:
    data = backend.upload_file(file_path)
    role_view = backend.process_data(data, role=current_role)
    # Render role_view dict into your info section
    # role_view keys: medicine_purpose, disease_stage, generic_alternatives, explanation, extras(optional)
except Exception as exc:
    # show error dialog
    print(exc)

# On "View Summary":
summary_text = backend.get_summary()

# On language select:
translated = backend.translate_summary(selected_language)

# On voice button:
tts_text = backend.voice_summary()  # pass to a future TTS module
"""


