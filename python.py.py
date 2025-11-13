"""
AI Medical Prescription Verification - python.py

What this script does (hackathon-ready starter):
- Extracts prescription text from image (optional) using Tesseract OCR
- Uses Hugging Face transformers for NER (medication extraction) and classification
- Sends text to IBM Watson NLU for entity analysis (optional; requires credentials)
- Performs simple rule-based checks:
  - Recognizes medication names
  - Flags known drug-drug interactions from a small built-in list
  - Checks simple dosage heuristics against example thresholds
- Produces a JSON verification report saved to disk

IMPORTANT DISCLAIMER:
This tool is a *prototype* and NOT a replacement for professional clinical review.
Do NOT use this for real patient care without clinical validation and regulatory approvals.

Dependencies (install these before running):
pip install transformers torch pytesseract pillow ibm-watson ibm-cloud-sdk-core regex

Also install Tesseract OCR separately (system package):
 - Ubuntu: sudo apt install tesseract-ocr
 - Windows: install from https://github.com/tesseract-ocr/tesseract

Environment variables (optional for IBM Watson NLU):
 - WATSON_API_KEY
 - WATSON_URL

Usage examples:
 - python ai_prescription_verifier_python.py --text "Take Paracetamol 500mg twice daily and Aspirin 75 mg once daily."
 - python ai_prescription_verifier_python.py --image prescription.jpg

For a hackathon, this is a complete runnable starter. Customize models and the drug DB as needed.
"""

import os
import re
import json
import argparse
from typing import List, Dict, Any, Tuple

# Optional: OCR
try:
    from PIL import Image
    import pytesseract
    OCR_AVAILABLE = True
except Exception:
    OCR_AVAILABLE = False

# Hugging Face Transformers (for NER / classification)
try:
    from transformers import pipeline
    HF_AVAILABLE = True
except Exception:
    HF_AVAILABLE = False

# IBM Watson NLU (optional)
try:
    from ibm_watson import NaturalLanguageUnderstandingV1
    from ibm_watson.natural_language_understanding_v1 import Features, EntitiesOptions, KeywordsOptions
    from ibm_cloud_sdk_core.authenticators import IAMAuthenticator
    WATSON_AVAILABLE = True
except Exception:
    WATSON_AVAILABLE = False

# ---------------------------
# Small built-in medication DB + rules
# ---------------------------
# This is a tiny example DB for demonstration only. Replace with a validated DB in production.
MED_DB = {
    "paracetamol": {
        "name": "Paracetamol",
        "common_dosages_mg": [500, 650],
        "max_daily_mg": 4000
    },
    "acetaminophen": {  # synonym
        "name": "Acetaminophen",
        "common_dosages_mg": [500, 650],
        "max_daily_mg": 4000
    },
    "aspirin": {
        "name": "Aspirin",
        "common_dosages_mg": [75, 100, 300],
        "max_daily_mg": 4000
    },
    "ibuprofen": {
        "name": "Ibuprofen",
        "common_dosages_mg": [200, 400, 600],
        "max_daily_mg": 2400
    },
    "warfarin": {
        "name": "Warfarin",
        "common_dosages_mg": [1, 2, 5],
        "max_daily_mg": 10
    }
}

# Tiny interaction list (bidirectional entries for simplicity)
KNOWN_INTERACTIONS = {
    ("aspirin", "warfarin"): "Increased bleeding risk when Aspirin is taken with Warfarin.",
    ("ibuprofen", "aspirin"): "Ibuprofen can reduce the antiplatelet effect of low-dose aspirin.",
    ("paracetamol", "warfarin"): "Paracetamol may potentiate the effect of warfarin with long-term high doses."
}

# ---------------------------
# Utilities
# ---------------------------

def normalize(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower())


def ocr_extract_text(image_path: str) -> str:
    """Run Tesseract OCR on an image and return extracted text.
    Returns empty string if OCR not available.
    """
    if not OCR_AVAILABLE:
        raise RuntimeError("pytesseract or PIL not installed. OCR not available.")
    img = Image.open(image_path)
    text = pytesseract.image_to_string(img)
    return text


# ---------------------------
# Watson NLU helper (optional)
# ---------------------------

def watson_analyze_text(text: str) -> Dict[str, Any]:
    """Analyze text using IBM Watson NLU (Entities + Keywords).
    Requires WATSON_API_KEY and WATSON_URL environment variables.
    Returns empty dict if not configured or unavailable.
    """
    if not WATSON_AVAILABLE:
        return {"available": False, "error": "ibm_watson SDK not installed"}

    api_key = os.getenv("WATSON_API_KEY")
    url = os.getenv("WATSON_URL")
    if not api_key or not url:
        return {"available": False, "error": "WATSON_API_KEY or WATSON_URL not set"}

    authenticator = IAMAuthenticator(api_key)
    nlu = NaturalLanguageUnderstandingV1(version="2021-08-01", authenticator=authenticator)
    nlu.set_service_url(url)

    try:
        response = nlu.analyze(
            text=text,
            features=Features(entities=EntitiesOptions(emotion=False, sentiment=False, limit=50),
                              keywords=KeywordsOptions(limit=10))).get_result()
        return {"available": True, "result": response}
    except Exception as e:
        return {"available": False, "error": str(e)}


# ---------------------------
# Hugging Face NER and classification
# ---------------------------

def init_hf_pipelines():
    """Initialize HF pipelines and cache them. Returns dict of pipelines or errors."""
    if not HF_AVAILABLE:
        return {"error": "transformers not installed"}

    pipelines = {}
    try:
        pipelines['ner'] = pipeline('ner', grouped_entities=True)
    except Exception as e:
        pipelines['ner_error'] = str(e)

    try:
        pipelines['classifier'] = pipeline('text-classification')
    except Exception as e:
        pipelines['classifier_error'] = str(e)

    return pipelines


def hf_extract_entities(pipeline_ner, text: str) -> List[Dict[str, Any]]:
    """Run HF NER pipeline and return grouped entities.
    We'll look for MEDICATION-like entities by heuristics (proper nouns, known med names).
    """
    if pipeline_ner is None:
        return []
    ner_out = pipeline_ner(text)
    # ner_out already grouped when grouped_entities=True
    # Normalize a bit
    normalized = []
    for ent in ner_out:
        e = {"entity": ent.get('entity_group') or ent.get('entity'),
             "word": ent.get('word'),
             "score": float(ent.get('score', 0.0))}
        normalized.append(e)
    return normalized


# ---------------------------
# Prescription parsing / verification functions
# ---------------------------

def extract_medications_from_text(text: str, hf_ner_pipeline) -> List[Dict[str, Any]]:
    """Extract medication mentions using heuristics + NER results.
    Returns list of dicts: {"name_raw":..., "name_norm":..., "dosage_mg":..., "frequency":...}
    """
    text_norm = normalize(text)

    meds_found = []

    # First: simple regex to find patterns like "Paracetamol 500mg" or "Aspirin 75 mg"
    rx = re.compile(r"([A-Za-z][A-Za-z0-9\- ]{1,40})[ ,]*([0-9]{1,4})\s*mg", re.IGNORECASE)
    for m in rx.finditer(text):
        name = m.group(1).strip()
        dose = int(m.group(2))
        name_key = normalize(name).split()[0]
        meds_found.append({"name_raw": name, "name_norm": name_key, "dosage_mg": dose, "context": m.group(0)})

    # Second: use HF NER to find proper nouns and medicine-like words
    try:
        ner_entities = hf_extract_entities(hf_ner_pipeline, text)
        for ent in ner_entities:
            word = ent['word']
            wnorm = normalize(word).strip()
            if wnorm == '':
                continue
            # If it's in our MED_DB, add it
            if wnorm in MED_DB and not any(d['name_norm'] == wnorm for d in meds_found):
                meds_found.append({"name_raw": word, "name_norm": wnorm, "dosage_mg": None, "context": 'NER'})
    except Exception:
        pass

    # Third: fuzzy match for known meds (very simple)
    for k in MED_DB.keys():
        if re.search(r"\b" + re.escape(k) + r"\b", text_norm):
            if not any(d['name_norm'] == k for d in meds_found):
                meds_found.append({"name_raw": MED_DB[k]['name'], "name_norm": k, "dosage_mg": None, "context": 'DB_match'})

    return meds_found


def detect_interactions(meds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Check pairwise interactions against KNOWN_INTERACTIONS."""
    warnings = []
    names = [m['name_norm'] for m in meds if m.get('name_norm')]
    for i in range(len(names)):
        for j in range(i+1, len(names)):
            a, b = names[i], names[j]
            key1 = (a, b)
            key2 = (b, a)
            if key1 in KNOWN_INTERACTIONS:
                warnings.append({"pair": [a, b], "message": KNOWN_INTERACTIONS[key1]})
            elif key2 in KNOWN_INTERACTIONS:
                warnings.append({"pair": [b, a], "message": KNOWN_INTERACTIONS[key2]})
    return warnings


def check_dosages(meds: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
    """Flag unusual dosages using MED_DB thresholds."""
    flags = []
    for m in meds:
        name = m.get('name_norm')
        dose = m.get('dosage_mg')
        if not name:
            continue
        db = MED_DB.get(name)
        if not db:
            continue
        if dose is None:
            flags.append({"name": name, "issue": "Dosage not specified"})
            continue
        # Very simple rule: single dose > max_daily_mg -> flag
        if dose > db['max_daily_mg']:
            flags.append({"name": name, "issue": f"Single dose {dose}mg exceeds example maximum {db['max_daily_mg']}mg"})
        # If dose not in common dosages list, flag as unusual
        if dose not in db['common_dosages_mg']:
            flags.append({"name": name, "issue": f"Dose {dose}mg is not a common typical dose in DB"})
    return flags


# ---------------------------
# Report building
# ---------------------------

def build_report(original_text: str, meds: List[Dict[str, Any]], interactions: List[Dict[str, Any]], dosage_flags: List[Dict[str, Any]], watson_result: Dict[str, Any]) -> Dict[str, Any]:
    report = {
        "original_text": original_text,
        "medications": meds,
        "interaction_warnings": interactions,
        "dosage_warnings": dosage_flags,
        "watson_analysis": watson_result,
        "disclaimer": "This is a prototype. Not a substitute for professional clinical review."
    }
    return report


# ---------------------------
# CLI / main
# ---------------------------

def main():
    parser = argparse.ArgumentParser(description='AI Medical Prescription Verification')
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--image', type=str, help='Path to prescription image (OCR)')
    group.add_argument('--text', type=str, help='Prescription text string')
    parser.add_argument('--output', type=str, default='verification_report.json', help='Output JSON file')
    args = parser.parse_args()

    text_input = ''
    if args.image:
        if not OCR_AVAILABLE:
            print('OCR not available. Please install pillow and pytesseract, and system tesseract.')
            return
        print(f'Running OCR on {args.image} ...')
        text_input = ocr_extract_text(args.image)
        print('OCR output:')
        print(text_input)
    else:
        text_input = args.text

    # Initialize HF pipelines (best-effort)
    hf_pipes = init_hf_pipelines()
    hf_ner = hf_pipes.get('ner') if isinstance(hf_pipes, dict) else None

    # Watson analysis (best-effort)
    watson_res = watson_analyze_text(text_input)

    meds = extract_medications_from_text(text_input, hf_ner)
    interactions = detect_interactions(meds)
    dosage_flags = check_dosages(meds)

    report = build_report(text_input, meds, interactions, dosage_flags, watson_res)

    with open(args.output, 'w', encoding='utf-8') as f:
        json.dump(report, f, ensure_ascii=False, indent=2)

    print(f'Report written to {args.output}')


# ---------------------------
# Quick test when run as script with sample text
# ---------------------------
if __name__ == '__main__':
    # If no arguments provided (useful in some hackathon runs), run a demo
    import sys
    if len(sys.argv) == 1:
        demo_text = """
        Mr. X: Take Paracetamol 500mg twice daily and Aspirin 75 mg once daily. Avoid Ibuprofen if possible. Patient is also on Warfarin 5 mg nightly.
        """
        # Write demo input to file
        open('demo_prescription.txt', 'w').write(demo_text)
        print('No CLI args provided. Running demo using demo_prescription.txt')
        sys.argv.extend(['--text', demo_text])
        main()
    else:
        main()
