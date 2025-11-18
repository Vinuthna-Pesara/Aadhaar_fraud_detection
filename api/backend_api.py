from fastapi import FastAPI, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
import uvicorn
import shutil
import os
import sys

sys.path.append(os.path.abspath(".."))

from ocr_preprocessor import ImprovedAadhaarOCRProcessor
from format_validator import AadhaarFormatValidator
from fraud_detector import AadhaarFraudDetector
from model import predict_aadhar

ocr = ImprovedAadhaarOCRProcessor()
validator = AadhaarFormatValidator()
fraud = AadhaarFraudDetector()

app = FastAPI(title="Aadhaar Verification API", version="1.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"], 
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

# Upload directory
UPLOAD_DIR = "api_uploads"
os.makedirs(UPLOAD_DIR, exist_ok=True)

def clean_json(value):
    import numpy as np
    import math

    # Handle numpy scalar (including NaN)
    if isinstance(value, (np.generic,)):
        v = value.item()
        return 0 if (v is None or isinstance(v, float) and math.isnan(v)) else v

    # Handle numpy arrays
    if isinstance(value, np.ndarray):
        arr = value.tolist()
        return [0 if (isinstance(x, float) and math.isnan(x)) else x for x in arr]

    # Handle dict
    if isinstance(value, dict):
        clean = {}
        for k, v in value.items():
            v = clean_json(v)
            clean[k] = 0 if (isinstance(v, float) and (v is None or math.isnan(v))) else v
        return clean

    # Handle list/tuple/set
    if isinstance(value, (list, tuple, set)):
        lst = [clean_json(v) for v in value]
        return [0 if (isinstance(x, float) and (x is None or math.isnan(x))) else x for x in lst]

    # Handle torch tensors
    try:
        import torch
        if isinstance(value, torch.Tensor):
            return clean_json(value.cpu().numpy())
    except:
        pass

    # Handle normal floats
    if isinstance(value, float) and math.isnan(value):
        return 0

    return value


@app.post("/verify")
async def verify_aadhaar(file: UploadFile = File(...)):

    file_path = os.path.join(UPLOAD_DIR, file.filename)

    with open(file_path, "wb") as buffer:
        shutil.copyfileobj(file.file, buffer)

    ocr_result = ocr.process_aadhaar_document_improved(file_path)
    format_result = validator.validate_document_format(file_path)

    fraud_result = fraud.calculate_fraud_score(
        ocr_result,
        format_result,
        file_path
    )

    fraud_score = float(fraud_result["fraud_score"])

    with open(file_path, "rb") as f:
        image_bytes = f.read()

    model_label, model_conf = predict_aadhar(image_bytes)
    model_conf = float(model_conf)

    combined_score = 0.2 * fraud_score + 0.8 * model_conf
    final_label = "Fake Aadhaar" if combined_score >= 0.5 else "Real Aadhaar"

    return clean_json({
        "final_label": final_label,
        "combined_score": combined_score,
        "ocr_details": ocr_result,
        "fraud_details": fraud_result,
        "ml_label": model_label,
        "ml_confidence": model_conf
    })

@app.get("/")
def home():
    return {"message": "Aadhaar Verification API is running"}

if __name__ == "__main__":
    uvicorn.run(
        "backend_api:app",   # ← correct file name here
        host="0.0.0.0",
        port=8000,
        reload=True
    )
