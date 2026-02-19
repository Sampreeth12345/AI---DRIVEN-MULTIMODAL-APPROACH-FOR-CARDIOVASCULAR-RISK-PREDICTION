"""
Cardiovascular Disease Risk Assessment System
==============================================

Production-grade Streamlit application integrating:
- Multimodal fusion model (coronary angiography + clinical data)
- ASCVD 10-year risk calculator
- LLM-powered clinical recommendations (Claude + RAG)

Author: CAD Multimodal Fusion Project
License: Research Use Only
"""

import streamlit as st
import torch
import torch.nn as nn
import torch.nn.functional as F
import numpy as np
import pandas as pd
from PIL import Image
import pickle
from pathlib import Path
import io
from typing import Dict, Tuple, Optional
import matplotlib.pyplot as plt
import seaborn as sns
from torchvision import transforms
from torchvision.models import resnet18, ResNet18_Weights

# Import our modules
try:
    from llm_integration import get_recommendations
    LLM_AVAILABLE = True
except ImportError:
    LLM_AVAILABLE = False
    print("Warning: LLM integration not available")

try:
    from risk_calculator import calculate_ascvd_risk, get_risk_category_color
    RISK_CALC_AVAILABLE = True
except ImportError:
    RISK_CALC_AVAILABLE = False
    print("Warning: Risk calculator not available")

# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="CAD Risk Assessment System",
    page_icon="❤️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
.main-header {
    font-size: 2.5rem;
    font-weight: bold;
    color: #2c3e50;
    text-align: center;
    padding: 1rem 0;
    border-bottom: 3px solid #e74c3c;
    margin-bottom: 2rem;
}
.severity-normal {
    background-color: #d5f4e6;
    padding: 1rem;
    border-left: 5px solid #2ecc71;
    border-radius: 5px;
    margin: 1rem 0;
}
.severity-mild {
    background-color: #fef5e7;
    padding: 1rem;
    border-left: 5px solid #f39c12;
    border-radius: 5px;
    margin: 1rem 0;
}
.severity-severe {
    background-color: #fadbd8;
    padding: 1rem;
    border-left: 5px solid #e74c3c;
    border-radius: 5px;
    margin: 1rem 0;
}
.metric-card {
    background-color: #f8f9fa;
    padding: 1.5rem;
    border-radius: 10px;
    box-shadow: 0 2px 4px rgba(0,0,0,0.1);
    margin: 1rem 0;
}
.recommendation-section {
    background-color: #ffffff;
    padding: 1.5rem;
    border-radius: 10px;
    border: 1px solid #e0e0e0;
    margin: 1rem 0;
}
</style>
""", unsafe_allow_html=True)

# ============================================================
# PATHS AND CONSTANTS
# ============================================================

BASE_DIR = Path(".")
RESULTS_DIR = BASE_DIR / "results"
PROCESSED_NHANES_DIR = BASE_DIR / "processed_data" / "NHANES"

# Label mapping from fusion model
LABEL_MAPPING = {0: "Normal", 1: "Mild", 2: "Severe"}
INVERSE_LABEL_MAPPING = {"Normal": 0, "Mild": 1, "Severe": 2}

# Image preprocessing (matches training pipeline)
IMG_SIZE = 224
IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]

# ============================================================
# MODEL ARCHITECTURES (from main training notebook)
# ============================================================

class ClinicalEncoder(nn.Module):
    """Clinical MLP encoder."""
    def __init__(self, in_dim: int, hidden: int = 256, num_classes: int = 3):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(in_dim, hidden),
            nn.BatchNorm1d(hidden),
            nn.GELU(),
            nn.Dropout(0.4),
            nn.Linear(hidden, hidden // 2),
            nn.BatchNorm1d(hidden // 2),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(hidden // 2, 64),
            nn.GELU(),
            nn.Linear(64, num_classes)
        )
    
    def forward(self, x):
        return self.net(x)


class FusionGate(nn.Module):
    """Learnable fusion gate."""
    def __init__(self, num_classes: int = 3):
        super().__init__()
        self.gate = nn.Sequential(
            nn.Linear(num_classes * 2, 32),
            nn.GELU(),
            nn.Linear(32, num_classes),
            nn.Sigmoid()
        )
    
    def forward(self, img_logit, clin_logit):
        g = self.gate(torch.cat([img_logit, clin_logit], dim=1))
        return g * img_logit + (1.0 - g) * clin_logit


class FusionModel(nn.Module):
    """Full multimodal fusion model."""
    def __init__(self, clinical_dim: int, num_classes: int = 3, pretrained: bool = False):
        super().__init__()
        
        # Vision encoder
        weights = ResNet18_Weights.DEFAULT if pretrained else None
        backbone = resnet18(weights=weights)
        feat_dim = backbone.fc.in_features
        backbone.fc = nn.Identity()
        self.vision_encoder = backbone
        
        self.image_head = nn.Sequential(
            nn.LayerNorm(feat_dim),
            nn.Dropout(0.4),
            nn.Linear(feat_dim, 256),
            nn.GELU(),
            nn.Dropout(0.3),
            nn.Linear(256, num_classes)
        )
        
        # Clinical encoder
        self.clinical_encoder = ClinicalEncoder(clinical_dim, 256, num_classes)
        
        # Fusion gate
        self.fusion_gate = FusionGate(num_classes)
    
    def forward(self, images, clinical):
        img_feat = self.vision_encoder(images)
        img_logit = self.image_head(img_feat)
        clin_logit = self.clinical_encoder(clinical)
        fused = self.fusion_gate(img_logit, clin_logit)
        return fused, img_logit, clin_logit


# ============================================================
# PREPROCESSING FUNCTIONS
# ============================================================

def preprocess_image(image: Image.Image) -> torch.Tensor:
    """
    Preprocess uploaded image for model inference.
    
    Matches the preprocessing pipeline from training:
    - Resize to 224x224
    - Convert to tensor
    - Normalize with ImageNet stats
    
    Args:
        image: PIL Image
        
    Returns:
        Preprocessed tensor (1, 3, 224, 224)
    """
    transform = transforms.Compose([
        transforms.Resize((IMG_SIZE, IMG_SIZE)),
        transforms.ToTensor(),
        transforms.Normalize(mean=IMAGENET_MEAN, std=IMAGENET_STD)
    ])
    
    # Convert grayscale to RGB if needed
    if image.mode != 'RGB':
        image = image.convert('RGB')
    
    # Apply transforms and add batch dimension
    tensor = transform(image).unsqueeze(0)
    return tensor


def create_dummy_clinical_vector(clinical_dim: int, severity: int) -> torch.Tensor:
    """
    Create a dummy clinical vector for image-only inference.
    
    In production, this would use actual patient clinical data.
    For demo purposes, we use a zero vector or class-conditional sampling.
    
    Args:
        clinical_dim: Feature dimension (22 from NHANES)
        severity: Predicted severity class (0/1/2)
        
    Returns:
        Clinical feature tensor (1, clinical_dim)
    """
    # Zero vector (neutral prior)
    vector = torch.zeros(1, clinical_dim, dtype=torch.float32)
    return vector


# ============================================================
# MODEL LOADING (cached for performance)
# ============================================================

@st.cache_resource
def load_fusion_model():
    """Load trained fusion model."""
    try:
        # Load scaler to get clinical_dim
        scaler_path = PROCESSED_NHANES_DIR / "nhanes_scaler.pkl"
        with open(scaler_path, "rb") as f:
            scaler_data = pickle.load(f)
        
        if isinstance(scaler_data, dict):
            clinical_dim = len(scaler_data["feature_cols"])
        else:
            clinical_dim = 22  # fallback
        
        # Initialize model
        device = torch.device("cpu")  # Use CPU for Streamlit deployment
        model = FusionModel(clinical_dim=clinical_dim, num_classes=3, pretrained=False)
        
        # Load weights
        model_path = RESULTS_DIR / "fusion_best.pth"
        if not model_path.exists():
            st.error(f"Model file not found: {model_path}")
            return None, None, clinical_dim
        
        state_dict = torch.load(model_path, map_location=device)
        model.load_state_dict(state_dict)
        model.eval()
        
        return model, device, clinical_dim
    
    except Exception as e:
        st.error(f"Failed to load model: {e}")
        return None, None, 22


# ============================================================
# INFERENCE FUNCTION
# ============================================================

def predict_stenosis(
    image: Image.Image,
    model: nn.Module,
    device: torch.device,
    clinical_dim: int
) -> Tuple[int, np.ndarray, torch.Tensor]:
    """
    Run inference on angiography image.
    
    Args:
        image: Uploaded PIL Image
        model: Loaded FusionModel
        device: torch device
        clinical_dim: Clinical feature dimension
        
    Returns:
        prediction: Class index (0/1/2)
        confidence_scores: Softmax probabilities [p_normal, p_mild, p_severe]
        fused_logit: Raw logits from fusion gate
    """
    # Preprocess image
    img_tensor = preprocess_image(image).to(device)
    
    # Create dummy clinical vector (in production, use real patient data)
    clinical_tensor = create_dummy_clinical_vector(clinical_dim, severity=0).to(device)
    
    # Inference
    with torch.no_grad():
        fused_logit, img_logit, clin_logit = model(img_tensor, clinical_tensor)
        probs = F.softmax(fused_logit, dim=1).cpu().numpy()[0]
        prediction = int(fused_logit.argmax(dim=1).item())
    
    return prediction, probs, fused_logit


# ============================================================
# VISUALIZATION FUNCTIONS
# ============================================================

def plot_confidence_scores(confidence_scores: np.ndarray) -> plt.Figure:
    """
    Create bar chart of model confidence scores.
    
    Args:
        confidence_scores: Array of [p_normal, p_mild, p_severe]
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(8, 4))
    
    labels = ["Normal", "Mild Stenosis", "Severe Stenosis"]
    colors = ["#2ecc71", "#f39c12", "#e74c3c"]
    
    bars = ax.barh(labels, confidence_scores * 100, color=colors, edgecolor="black")
    
    # Add percentage labels
    for i, (bar, score) in enumerate(zip(bars, confidence_scores)):
        ax.text(score * 100 + 1, i, f"{score*100:.1f}%", 
                va='center', fontweight='bold', fontsize=11)
    
    ax.set_xlabel("Confidence (%)", fontsize=12, fontweight='bold')
    ax.set_xlim(0, 105)
    ax.set_title("Model Prediction Confidence", fontsize=14, fontweight='bold')
    ax.grid(axis='x', alpha=0.3)
    
    plt.tight_layout()
    return fig


def plot_risk_gauge(risk_percent: float) -> plt.Figure:
    """
    Create gauge chart for 10-year ASCVD risk.
    
    Args:
        risk_percent: Risk percentage (0-100)
        
    Returns:
        Matplotlib figure
    """
    fig, ax = plt.subplots(figsize=(6, 4), subplot_kw={'projection': 'polar'})
    
    # Risk thresholds
    thresholds = [5, 7.5, 20, 100]
    colors = ['#2ecc71', '#f39c12', '#e67e22', '#e74c3c']
    labels = ['Low\n(<5%)', 'Borderline\n(5-7.5%)', 
              'Intermediate\n(7.5-20%)', 'High\n(≥20%)']
    
    # Plot gauge segments
    theta = np.linspace(0, np.pi, 100)
    for i in range(len(thresholds)):
        start = 0 if i == 0 else thresholds[i-1]
        end = thresholds[i]
        mask = (theta >= np.pi * start / 100) & (theta <= np.pi * end / 100)
        ax.fill_between(theta[mask], 0, 1, color=colors[i], alpha=0.7)
    
    # Plot needle
    risk_angle = np.pi * (1 - min(risk_percent, 100) / 100)
    ax.plot([risk_angle, risk_angle], [0, 0.9], 'k-', linewidth=3)
    ax.plot(risk_angle, 0.9, 'ko', markersize=10)
    
    # Formatting
    ax.set_theta_zero_location('W')
    ax.set_theta_direction(1)
    ax.set_ylim(0, 1)
    ax.set_yticks([])
    ax.set_xticks(np.linspace(0, np.pi, 5))
    ax.set_xticklabels(['100%', '75%', '50%', '25%', '0%'])
    ax.set_title(f"10-Year ASCVD Risk: {risk_percent:.1f}%", 
                 fontsize=14, fontweight='bold', pad=20)
    
    plt.tight_layout()
    return fig


# Continue in Part 2...
"""
Streamlit App - Part 2: Main UI Logic
======================================
"""

# This file continues from app_part1.py
# In deployment, merge both parts into single app.py

# Import everything from part 1
# (In actual deployment, this would all be in one file)

# ============================================================
# MAIN APPLICATION
# ============================================================

def main():
    """Main Streamlit application."""
    
    # Header
    st.markdown('<div class="main-header">❤️ Cardiovascular Disease Risk Assessment System</div>', 
                unsafe_allow_html=True)
    
    st.markdown("""
    **Multimodal AI System** combining coronary angiography imaging analysis with clinical risk factors  
    🔬 *Research Use Only — Not for Clinical Diagnosis*
    """)
    
    # Sidebar
    with st.sidebar:
        st.image("https://via.placeholder.com/300x100/e74c3c/ffffff?text=CAD+Risk+Assessment", 
                 use_column_width=True)
        
        st.markdown("### About This System")
        st.info("""
        This system integrates:
        - **Deep Learning**: ResNet18 + Clinical MLP Fusion
        - **Medical Guidelines**: ACC/AHA 2019 Primary Prevention
        - **LLM Reasoning**: Claude 3.5 with RAG
        - **Risk Scoring**: ASCVD Pooled Cohort Equations
        """)
        
        st.markdown("### Model Performance")
        st.metric("Test Accuracy", "83.8%")
        st.metric("Weighted F1", "0.83")
        st.metric("Severe F1", "0.78")
        
        st.markdown("---")
        st.caption("Developed by CAD Multimodal Fusion Project")
    
    # Main content tabs
    tab1, tab2, tab3 = st.tabs([
        "🖼️ Image Analysis",
        "📊 10-Year Risk Calculator",
        "📚 About & Documentation"
    ])
    
    # ========================================
    # TAB 1: IMAGE ANALYSIS
    # ========================================
    
    with tab1:
        st.header("Coronary Angiography Analysis")
        
        # Load model
        with st.spinner("Loading fusion model..."):
            model, device, clinical_dim = load_fusion_model()
        
        if model is None:
            st.error("❌ Failed to load model. Check that `results/fusion_best.pth` exists.")
            return
        
        st.success("✅ Model loaded successfully")
        
        # File uploader
        uploaded_file = st.file_uploader(
            "Upload Coronary Angiography Image",
            type=["png", "jpg", "jpeg"],
            help="Upload a coronary angiography image for stenosis severity assessment"
        )
        
        if uploaded_file is not None:
            # Display uploaded image
            image = Image.open(uploaded_file)
            
            col1, col2 = st.columns([1, 1])
            
            with col1:
                st.subheader("Uploaded Image")
                st.image(image, use_column_width=True, caption="Coronary Angiography")
            
            # Run inference
            with col2:
                st.subheader("Analysis Results")
                
                with st.spinner("Analyzing image..."):
                    prediction, confidence_scores, _ = predict_stenosis(
                        image, model, device, clinical_dim
                    )
                
                severity = LABEL_MAPPING[prediction]
                
                # Display prediction
                if severity == "Normal":
                    st.markdown(f"""
                    <div class="severity-normal">
                    <h3>✅ Prediction: {severity}</h3>
                    <p>No significant coronary artery stenosis detected.</p>
                    </div>
                    """, unsafe_allow_html=True)
                elif severity == "Mild":
                    st.markdown(f"""
                    <div class="severity-mild">
                    <h3>⚠️ Prediction: {severity} Stenosis</h3>
                    <p>Mild coronary artery narrowing detected (20-60% stenosis).</p>
                    </div>
                    """, unsafe_allow_html=True)
                else:
                    st.markdown(f"""
                    <div class="severity-severe">
                    <h3>🚨 Prediction: {severity} Stenosis</h3>
                    <p>Significant coronary artery stenosis detected (≥60% narrowing).</p>
                    </div>
                    """, unsafe_allow_html=True)
            
            # Confidence scores visualization
            st.subheader("Model Confidence Scores")
            fig = plot_confidence_scores(confidence_scores)
            st.pyplot(fig)
            
            # LLM-powered recommendations
            if LLM_AVAILABLE:
                st.subheader("🤖 AI-Powered Clinical Recommendations")
                st.info("Generating evidence-based recommendations using ACC/AHA guidelines...")
                
                try:
                    with st.spinner("Consulting medical knowledge base..."):
                        recommendations = get_recommendations(
                            prediction=prediction,
                            confidence_scores=confidence_scores
                        )
                    
                    # Display recommendations
                    with st.expander("📋 Diagnosis Explanation", expanded=True):
                        st.markdown(recommendations.get("diagnosis_explanation", "N/A"))
                    
                    with st.expander("🥗 Lifestyle Modifications"):
                        st.markdown(recommendations.get("lifestyle_modifications", "N/A"))
                    
                    with st.expander("💊 Medication Guidance"):
                        st.markdown(recommendations.get("medication_guidance", "N/A"))
                    
                    with st.expander("🔬 Testing Recommendations"):
                        st.markdown(recommendations.get("testing_recommendations", "N/A"))
                    
                    with st.expander("📅 Follow-up Schedule"):
                        st.markdown(recommendations.get("followup_schedule", "N/A"))
                
                except Exception as e:
                    st.error(f"Failed to generate recommendations: {e}")
                    st.info("Ensure ANTHROPIC_API_KEY is set in .env file")
            
            else:
                st.warning("⚠️ LLM integration not available. Install dependencies and configure API key.")
            
            # Download report button
            st.markdown("---")
            if st.button("📄 Generate PDF Report"):
                st.info("PDF report generation feature coming soon!")
    
    # ========================================
    # TAB 2: 10-YEAR RISK CALCULATOR
    # ========================================
    
    with tab2:
        st.header("ASCVD 10-Year Risk Calculator")
        st.markdown("""
        Calculate 10-year atherosclerotic cardiovascular disease (ASCVD) risk using the  
        **2013 ACC/AHA Pooled Cohort Equations** with risk enhancers per 2019 guidelines.
        """)
        
        if not RISK_CALC_AVAILABLE:
            st.error("Risk calculator module not available.")
            return
        
        # Input form
        st.subheader("Enter Patient Clinical Data")
        
        col1, col2, col3 = st.columns(3)
        
        with col1:
            age = st.number_input("Age (years)", min_value=40, max_value=79, value=55, 
                                  help="Valid range: 40-79 years")
            sex = st.selectbox("Sex", ["Male", "Female"])
            race = st.selectbox("Race", ["White", "Black", "Other"])
            total_chol = st.number_input("Total Cholesterol (mg/dL)", 
                                         min_value=130, max_value=320, value=200)
        
        with col2:
            hdl = st.number_input("HDL Cholesterol (mg/dL)", 
                                  min_value=20, max_value=100, value=50)
            systolic_bp = st.number_input("Systolic Blood Pressure (mmHg)", 
                                          min_value=90, max_value=200, value=120)
            on_bp_meds = st.checkbox("On Blood Pressure Medication")
            diabetes = st.checkbox("Diabetes")
        
        with col3:
            current_smoker = st.checkbox("Current Smoker")
            bmi = st.number_input("BMI (kg/m²)", min_value=15.0, max_value=50.0, 
                                  value=25.0, step=0.1)
            hba1c = st.number_input("HbA1c (%)", min_value=4.0, max_value=14.0, 
                                    value=5.5, step=0.1)
            hs_crp = st.number_input("hs-CRP (mg/L)", min_value=0.0, max_value=20.0, 
                                     value=1.0, step=0.1)
        
        # Calculate button
        if st.button("🧮 Calculate ASCVD Risk", type="primary"):
            try:
                result = calculate_ascvd_risk(
                    age=age,
                    sex=sex,
                    race=race,
                    total_cholesterol=total_chol,
                    hdl_cholesterol=hdl,
                    systolic_bp=systolic_bp,
                    on_bp_medication=on_bp_meds,
                    diabetes=diabetes,
                    current_smoker=current_smoker,
                    bmi=bmi,
                    hba1c=hba1c,
                    hs_crp=hs_crp
                )
                
                # Display results
                st.markdown("---")
                st.subheader("📊 Risk Assessment Results")
                
                # Main risk metric
                risk_pct = result["risk_percent"]
                category = result["risk_category"]
                color = get_risk_category_color(category)
                
                st.markdown(f"""
                <div class="metric-card">
                <h2 style="color: {color}; margin: 0;">
                {risk_pct}% 10-Year ASCVD Risk
                </h2>
                <h3 style="color: {color}; margin-top: 0.5rem;">
                Risk Category: {category}
                </h3>
                </div>
                """, unsafe_allow_html=True)
                
                # Risk gauge
                col1, col2 = st.columns([2, 1])
                
                with col1:
                    fig = plot_risk_gauge(risk_pct)
                    st.pyplot(fig)
                
                with col2:
                    st.markdown("**Risk Stratification:**")
                    st.markdown("- 🟢 **Low**: <5%")
                    st.markdown("- 🟡 **Borderline**: 5-7.5%")
                    st.markdown("- 🟠 **Intermediate**: 7.5-20%")
                    st.markdown("- 🔴 **High**: ≥20%")
                
                # Clinical interpretation
                st.markdown("---")
                st.subheader("🩺 Clinical Interpretation")
                st.info(result["clinical_interpretation"])
                
                # Risk enhancers
                if result["risk_enhancers"]:
                    st.warning("**Risk Enhancers Present:**")
                    for enhancer in result["risk_enhancers"]:
                        st.markdown(f"- {enhancer}")
                    
                    if result["escalation_warranted"]:
                        st.error("""
                        ⚠️ **Risk Escalation Warranted**: Consider more intensive 
                        preventive therapy (e.g., statin initiation or intensification).
                        """)
                
                # Treatment recommendations
                st.markdown("---")
                st.subheader("💊 Treatment Recommendations")
                
                if category == "Low":
                    st.success("""
                    **Low Risk Management:**
                    - Focus on healthy lifestyle behaviors
                    - Repeat risk assessment in 4-6 years
                    - Statin therapy generally not indicated
                    """)
                elif category == "Borderline":
                    st.warning("""
                    **Borderline Risk Management:**
                    - Clinician-patient risk discussion recommended
                    - Consider moderate-intensity statin if risk enhancers present
                    - Consider CAC scoring for risk stratification
                    - Emphasize lifestyle modifications
                    """)
                elif category == "Intermediate":
                    st.warning("""
                    **Intermediate Risk Management:**
                    - Moderate-intensity statin recommended
                    - Consider CAC scoring if decision uncertain
                    - Target LDL-C reduction 30-49%
                    - Monitor lipids every 3-6 months initially
                    """)
                else:  # High
                    st.error("""
                    **High Risk Management:**
                    - High-intensity statin strongly recommended
                    - Target LDL-C reduction ≥50%
                    - Consider cardiology referral
                    - Aggressive risk factor modification
                    - Close monitoring every 3-6 months
                    """)
            
            except ValueError as e:
                st.error(f"Invalid input: {e}")
            except Exception as e:
                st.error(f"Calculation error: {e}")
    
    # ========================================
    # TAB 3: DOCUMENTATION
    # ========================================
    
    with tab3:
        st.header("About This System")
        
        st.markdown("""
        ### 🎯 System Overview
        
        This cardiovascular disease risk assessment system integrates cutting-edge AI 
        with evidence-based medical guidelines to provide comprehensive cardiovascular 
        risk evaluation.
        
        ### 🔬 Technical Architecture
        
        **1. Multimodal Fusion Model**
        - **Vision Branch**: ResNet18 CNN trained on coronary angiography images
        - **Clinical Branch**: MLP trained on NHANES population health data
        - **Fusion Gate**: Learned weighted combination of image + clinical predictions
        - **Performance**: 83.8% accuracy, 0.83 weighted F1, 0.78 severe stenosis F1
        
        **2. ASCVD Risk Calculator**
        - Implements 2013 ACC/AHA Pooled Cohort Equations
        - Validated for ages 40-79
        - Incorporates risk enhancers per 2019 ACC/AHA guidelines
        
        **3. LLM Reasoning Engine**
        - Anthropic Claude 3.5 Sonnet with Retrieval-Augmented Generation
        - Grounded in ACC/AHA 2019 Primary Prevention Guidelines
        - Generates personalized, evidence-based recommendations
        
        ### 📊 Training Data
        
        - **CADICA Dataset**: 7,165 labeled coronary angiography images
        - **NHANES Dataset**: 11,933 patient clinical profiles
        - **Class Distribution**: Balanced via weighted sampling and focal loss
        
        ### 📚 Medical Guidelines
        
        All recommendations are grounded in:
        - 2019 ACC/AHA Guideline on the Primary Prevention of Cardiovascular Disease
        - 2013 ACC/AHA Guideline on the Assessment of Cardiovascular Risk
        
        ### ⚠️ Important Disclaimers
        
        - **Research Use Only**: This system is for research and educational purposes
        - **Not FDA Approved**: Not approved for clinical diagnosis or treatment decisions
        - **Clinical Validation Required**: All predictions should be verified by qualified physicians
        - **No Patient Data Storage**: Uploaded images are not stored or transmitted
        
        ### 📖 Citation
        
        If you use this system in your research, please cite:
        ```
        [Your publication details here]
        ```
        
        ### 📧 Contact
        
        For questions or collaboration: [your email]
        """)
        
        st.markdown("---")
        st.caption("""
        **Version**: 1.0.0  
        **Last Updated**: 2024  
        **License**: Research Use Only
        """)


# ============================================================
# RUN APPLICATION
# ============================================================

if __name__ == "__main__":
    main()
