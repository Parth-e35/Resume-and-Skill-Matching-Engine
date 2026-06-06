import streamlit as st
import joblib
import re
import numpy as np
from pdfminer.high_level import extract_text

# -------------------------------
# PAGE CONFIG
# -------------------------------
st.set_page_config(
    page_title="Resume AI Screener",
    page_icon="📄",
    layout="wide"
)

# -------------------------------
# LOAD MODEL
# -------------------------------
model = joblib.load("../models/best_model.pkl")

# -------------------------------
# HARDCODED SKILLS (IMPORTANT)
# SAME AS TRAINING
# -------------------------------
skills = [
"python","sql","excel",
"html","css","javascript","git",
"machine learning","data analysis",
"seo","marketing",
"photoshop","figma",
"communication","react","power bi"
]

# -------------------------------
# CUSTOM CSS
# -------------------------------
st.markdown("""
    <style>
    .main {
        background-color: #ffffff;
    }
    .title {
        text-align: center;
        font-size: 60px;
        font-weight: bold;
        color: #ffffff;
    }
    .subtitle {
        text-align: center;
        font-size: 20px;
        color: #7f8c8d;
    }
    </style>
""", unsafe_allow_html=True)

# -------------------------------
# HEADER
# -------------------------------
st.markdown('<div class="title">📄 Resume AI Screener</div>', unsafe_allow_html=True)
st.markdown('<div class="subtitle">Upload resume and get best role prediction instantly</div>', unsafe_allow_html=True)
st.write("")

# -------------------------------
# TEXT CLEANING
# -------------------------------
def clean(text):
    text = text.lower()
    text = re.sub(r'[^a-z ]', ' ', text)
    return text

# -------------------------------
# FEATURE EXTRACTION
# -------------------------------
def extract_features(text):
    text = clean(text)
    features = []
    
    for skill in skills:
        if skill in text:
            features.append(1)
        else:
            features.append(0)
    
    return features

# -------------------------------
# LAYOUT
# -------------------------------
col1, col2 = st.columns([1, 1])

# -------------------------------
# LEFT SIDE - UPLOAD
# -------------------------------
with col1:
    st.subheader("📤 Upload Resume")
    
    uploaded_file = st.file_uploader(
        "Choose PDF file",
        type=["pdf"]
    )

# -------------------------------
# RIGHT SIDE - RESULTS
# -------------------------------
with col2:
    st.subheader("📊 Prediction Result")
    
    if uploaded_file is not None:
        
        with st.spinner("Analyzing Resume..."):
            
            # Save temp file
            with open("temp.pdf", "wb") as f:
                f.write(uploaded_file.read())
            
            # Extract text
            text = extract_text("temp.pdf")
            
            # Convert to features
            features = extract_features(text)
            
            # Prediction
            prediction = model.predict([features])[0]
            
            # Probabilities
            probs = model.predict_proba([features])
            confidence = max(probs[0]) * 100
            
            # -------------------------------
            # DISPLAY RESULT
            # -------------------------------
            st.success(f"🎯 Predicted Role: {prediction}")
            
            #st.progress(int(confidence))
            #st.write(f"Confidence: **{confidence:.2f}%**")
            
            st.balloons()
            
            # -------------------------------
            # TOP 3 ROLES
            # -------------------------------
            st.write("### 🔥 Top Role Suggestions")
            
            classes = model.classes_
            top3_idx = np.argsort(probs[0])[-3:]
            
            for i in reversed(top3_idx):
                st.info(f"{classes[i]}")
            
            # -------------------------------
            # DETECTED SKILLS
            # -------------------------------
            st.write("### 🧠 Detected Skills")
            
            detected_skills = [
                skills[i] for i in range(len(skills)) if features[i] == 1
            ]
            
            if detected_skills:
                st.write(", ".join(detected_skills))
            else:
                st.write("No major skills detected")

# -------------------------------
# FOOTER
# -------------------------------
st.markdown("---")
st.markdown("Built using Streamlit | Resume AI Project")