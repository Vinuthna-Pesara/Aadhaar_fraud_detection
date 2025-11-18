# main.py (Streamlit UI that calls FastAPI backend)
import streamlit as st
from PIL import Image
import os, time, cv2, numpy as np, pandas as pd
import pytesseract
import requests
import json

# Set Tesseract path (keep if you use local OCR)
pytesseract.pytesseract.tesseract_cmd = r"C:\Program Files\Tesseract-OCR\tesseract.exe"

# Import local modules (still used for local fallback if you want)
from utils import append_log, read_logs, save_bytes_to_file

# NOTE: we do NOT instantiate heavy modules here because backend performs ML.
# Ensure uploads folder exists
os.makedirs("uploads", exist_ok=True)

# ----------------- Streamlit Config -----------------
st.set_page_config(page_title="Aadhaar Verification Dashboard", layout="wide")

# ----------------- Styling -----------------
st.markdown("""<style>
/* compact CSS kept as you had */
body { background-color: #FAFAFA; font-family: 'Segoe UI'; }
h1 { background-color: #0078D7; color: #ffffff; padding: 6px 10px; margin-bottom: 5px; font-size: 30px; border-radius: 6px; text-align: center; }
main .block-container { max-width: 1100px; padding-top: 0.5rem; }
.upload-box { border: 2px dashed #0078D7; border-radius: 6px; padding: 12px; background-color: #F0F8FF; text-align: center; font-size: 14px; }
.upload-box:hover { background-color: #E6F3FF; }
div.stButton > button { background-color: #0078D7; color: white; font-size: 14px; border-radius: 6px; padding: 6px 14px; }
div.stButton > button:hover { background-color: #005fa3; }
.result-box { padding: 12px; border-radius: 8px; text-align: center; margin-top: 10px; }
.result-box h3 { margin: 0; font-size: 22px; }
.result-box p { margin: 4px 0 0 0; font-size: 14px; }
img { border-radius: 6px; max-height: 280px !important; object-fit: contain; }
</style>""", unsafe_allow_html=True)

# ----------------- Title -----------------
st.title("Aadhaar Verification & Fraud Detection")

# ----------------- Sidebar Stats -----------------
df_logs = read_logs("logs.csv")
st.sidebar.title("📊 Statistics")

if not df_logs.empty:
    total = len(df_logs)
    real = len(df_logs[df_logs['status']=="Real Aadhaar"])
    fake = len(df_logs[df_logs['status']=="Fake Aadhaar"])
else:
    total = real = fake = 0

st.sidebar.metric("Total Processed", total)
st.sidebar.metric("Real Aadhaar", real)
st.sidebar.metric("Fake Aadhaar", fake)

if not df_logs.empty:
    st.sidebar.subheader("Recent Logs")
    st.sidebar.dataframe(df_logs.tail(5), use_container_width=True)
    st.sidebar.subheader("Aadhaar Status Chart")
    st.sidebar.bar_chart(df_logs['status'].value_counts())

# ----------------- Input Section -----------------
st.subheader("1️⃣ Provide Aadhaar Input")

input_option = st.radio(
    "Select Method",
    ["Upload Image", "Use Camera", "Enter Aadhaar Number"],
    horizontal=True
)

image_bytes, aadhaar_number_input = None, None

if input_option == "Upload Image":
    st.markdown('<div class="upload-box">🖼️ Upload Aadhaar Image</div>', unsafe_allow_html=True)
    uploaded_file = st.file_uploader("Upload Aadhaar Image", type=["jpg", "jpeg", "png"], label_visibility="collapsed")
    if uploaded_file:
        image_bytes = uploaded_file.read()

elif input_option == "Use Camera":
    captured_image = st.camera_input("📸 Capture Aadhaar Image")
    if captured_image:
        image_bytes = captured_image.read()

else:
    aadhaar_number_input = st.text_input("🔢 Enter Aadhaar Number")

st.info("Upload or capture a clear Aadhaar image for best accuracy.")

# ----------------- helper to draw boxes (works with both response shapes) -----------------
def get_easyocr_boxes_from_result(result):
    """
    Accepts `result` dict from backend and returns list of (bbox, text, conf)
    Handles either result['ocr_results']['easyocr_boxes'] or result['ocr_details']['easyocr_boxes'].
    """
    if not result:
        return []
    # Try multiple keys
    for k in ("ocr_results", "ocr_details", "ocr"):
        sub = result.get(k)
        if isinstance(sub, dict) and "easyocr_boxes" in sub:
            return sub["easyocr_boxes"]
    # last-ditch: maybe backend returned boxes at top-level
    if "easyocr_boxes" in result:
        return result["easyocr_boxes"]
    return []

@st.cache_data(show_spinner=False)
def visualize_aadhaar_fields_from_bytes(image_path, easyocr_boxes):
    try:
        image = cv2.imread(image_path)
        if image is None:
            return None
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        for bbox, text, conf in easyocr_boxes:
            try:
                pts = np.array(bbox, np.int32)
                cv2.polylines(image, [pts], True, (0, 255, 0), 2)
            except Exception:
                continue
        return image
    except Exception:
        return None

# ----------------- Run Verification -----------------
st.markdown("<br>", unsafe_allow_html=True)
verify_button = st.button("Run Verification")

if verify_button:
    if not image_bytes and not aadhaar_number_input:
        st.warning("Please provide an Aadhaar image or number.")
    else:
        with st.spinner("⏳ Processing Aadhaar document..."):
            # If the user provided only Aadhaar number, do a simple local check
            if aadhaar_number_input and not image_bytes:
                # basic format check
                num = "".join([c for c in aadhaar_number_input if c.isdigit()])
                if len(num) != 12:
                    st.error("Invalid Aadhaar number format. It must be 12 digits.")
                    st.stop()
                # call a number-only endpoint if you have one, else show simple message
                st.info("Aadhaar number accepted (no image checks performed).")
                st.stop()

            # Prepare multipart payload correctly with filename and mime type
            files = {}
            try:
                # guess mime
                files = {"file": ("upload.jpg", image_bytes, "image/jpeg")}
            except Exception:
                files = {"file": ("upload.jpg", image_bytes)}

            # Call backend safely and handle errors
            backend_url = "http://127.0.0.1:8000/verify"
            try:
                response = requests.post(backend_url, files=files, timeout=30)
                response.raise_for_status()
                result = response.json()
            except requests.exceptions.RequestException as e:
                st.error(f"Could not reach backend API at {backend_url}.\nError: {str(e)}")
                st.stop()
            except ValueError:
                st.error("Backend returned invalid JSON.")
                st.stop()

        # ---- Display images and visualizations ----
        col1, col2 = st.columns([1, 1])
        # Save uploaded bytes to a temp file for visualization
        temp_path = save_bytes_to_file(image_bytes, folder="uploads", filename=f"temp_{int(time.time())}.jpg")

        with col1:
            st.markdown("### Original Image")
            # use width='stretch' recommended by Streamlit notice
            st.image(temp_path, width='stretch')

        # Detect easyocr boxes from result (supports multiple response shapes)
        easyocr_boxes = get_easyocr_boxes_from_result(result)
        viz_img = visualize_aadhaar_fields_from_bytes(temp_path, easyocr_boxes)

        with col2:
            st.markdown("### Detected Fields")
            if viz_img is not None:
                st.image(viz_img, width='stretch')
            else:
                st.write("No detected-field visualization available.")

        st.markdown("<hr>", unsafe_allow_html=True)

        # Normalize result keys: support multiple backend formats
        # prefer new style keys if present
        ocr_res = result.get("ocr_results") or result.get("ocr_details") or result.get("ocr") or {}
        fraud_res = result.get("fraud_results") or result.get("fraud_details") or result.get("fraud") or {}
        model_label = result.get("model_label") or result.get("ml_label") or result.get("ml_prediction") or result.get("ml_label")
        combined_score = result.get("combined_score") or result.get("score") or result.get("ml_confidence") or 0.0
        final_label = result.get("final_label") or ("Fake Aadhaar" if combined_score >= 0.5 else "Real Aadhaar")

        # Result Box
        st.subheader("Verification Summary")
        color = "#4CAF50" if final_label == "Real Aadhaar" else "#F44336"
        icon = "✅" if final_label == "Real Aadhaar" else "❌"

        st.markdown(f"""
        <div class="result-box" style='background-color:{color};'>
            <h3 style='color:white;'>{icon} {final_label}</h3>
            <p style='color:white;'>Confidence: {float(combined_score)*100:.2f}%</p>
        </div>
        """, unsafe_allow_html=True)

        # Details Row
        colA, colB = st.columns(2)

        with colA:
            with st.expander("📋 Extracted Fields", expanded=True):
                st.json({
                    "Name": ocr_res.get('name','N/A'),
                    "DOB": ocr_res.get('dob','N/A'),
                    "Gender": ocr_res.get('gender','N/A'),
                    "Aadhaar Number": ocr_res.get('aadhaar_number','N/A')
                })

        with colB:
            with st.expander("📊 Fraud Score Details", expanded=True):
                # fraud_res may contain 'component_scores' or full details
                comp = fraud_res.get("component_scores") if isinstance(fraud_res, dict) else None
                if not comp:
                    comp = fraud_res
                st.json(comp or {})

            st.info(f"Model Prediction: {model_label or 'N/A'}")

        # Logging (anonymize Aadhaar in production)
        try:
            append_log({
                "timestamp": time.time(),
                "aadhaar_number": ocr_res.get("aadhaar_number", "N/A"),
                "status": final_label,
                "fraud_score": float(combined_score)
            }, log_file="logs.csv")
        except Exception as e:
            st.warning(f"Could not append log: {e}")

