import streamlit as st
import pandas as pd
import joblib
import plotly.graph_objects as go

# ---------------- Page Configuration ----------------
st.set_page_config(
    page_title="AILD Cirrhosis Predictor",
    page_icon="🏥",
    layout="wide"
)

# ---------------- Load Model ----------------
@st.cache_resource
def load_model():
    try:
        return joblib.load('aild_cirrhosis_model.pkl')
    except:
        st.error("Model file 'aild_cirrhosis_model.pkl' not found. Please check your repository.")
        return None

model = load_model()

# ---------------- Custom CSS ----------------
st.markdown("""
    <style>
    .main {background-color: #F8F9FA;}
    .stButton>button {
        width: 100%;
        background-color: #007BFF;
        color: white;
        font-weight: bold;
        border-radius: 8px;
        height: 50px;
    }
    .suggestion-box {
        background-color: #FFF3CD;
        border-left: 6px solid #FFA000;
        padding: 15px;
        border-radius: 5px;
        margin-top: 20px;
        color: #856404;
    }
    .normal-box {
        background-color: #D4EDDA;
        border-left: 6px solid #28A745;
        padding: 15px;
        border-radius: 5px;
        margin-top: 20px;
        color: #155724;
    }
    </style>
    """, unsafe_allow_html=True)

# ---------------- Header ----------------
st.title("🏥 AILD Cirrhosis Risk Prediction Tool")
st.markdown("""
This tool predicts the probability of **Liver Cirrhosis (F4 stage)** in patients with Autoimmune Liver Diseases (AILD).  
Based on: **C4**, **G73**, **Splenomegaly**, and **Liver Stiffness (SWE)**.
""")
st.markdown("---")

# ---------------- Layout: Sidebar Inputs & Main Output ----------------

with st.sidebar:
    st.header("📝 Patient Indicators")
    st.info("Please adjust the values below:")
    
    # User Inputs
    c4_val = st.number_input("C4 (Complement C4, g/L)", 
                             min_value=0.0, max_value=5.0, value=0.20, step=0.01, format="%.2f")
    
    g73_val = st.number_input("G73 Level", 
                              min_value=0.0, max_value=1000.0, value=96.0, step=1.0)
    
    # Splenomegaly logic
    sp_display = st.radio("Splenomegaly (Spleen Enlargement)", 
                          options=["No", "Yes"], horizontal=True)
    sp_val = 1 if sp_display == "Yes" else 0
    
    swe_val = st.slider("Liver Stiffness (SWE, kPa)", 
                        min_value=0.0, max_value=75.0, value=5.0, step=0.1)

    st.markdown("---")
    predict_btn = st.button("Run Prediction")

# ---------------- Main Display ----------------

col1, col2 = st.columns([1, 1])

if predict_btn and model:
    # Prepare input
    input_data = pd.DataFrame([[c4_val, g73_val, sp_val, swe_val]], 
                              columns=['C4', 'G73', 'sp', 'swe'])
    
    # Prediction
    probability = model.predict_proba(input_data)[0][1]
    risk_percent = probability * 100
    
    # Determine Risk Level
    if risk_percent < 50:
        risk_level = "Low Probability of Cirrhosis"
        color_code = "green"
    else:
        risk_level = "High Probability of Cirrhosis"
        color_code = "red"

    # --- Visualization (Gauge Chart) ---
    with col1:
        fig = go.Figure(go.Indicator(
            mode = "gauge+number",
            value = risk_percent,
            domain = {'x': [0, 1], 'y': [0, 1]},
            title = {'text': "Cirrhosis Probability", 'font': {'size': 24}},
            number = {'suffix': "%", 'font': {'color': color_code, 'size': 40}},
            gauge = {
                'axis': {'range': [0, 100], 'tickwidth': 1},
                'bar': {'color': color_code},
                'bgcolor': "white",
                'borderwidth': 2,
                'bordercolor': "gray",
                'steps': [
                    {'range': [0, 50], 'color': 'rgba(0, 255, 0, 0.1)'},
                    {'range': [50, 100], 'color': 'rgba(255, 0, 0, 0.1)'}],
                'threshold': {
                    'line': {'color': "red", 'width': 4},
                    'thickness': 0.75,
                    'value': risk_percent}
            }
        ))
        st.plotly_chart(fig, use_container_width=True)

    # --- Advice Section ---
    with col2:
        st.subheader("📊 Prediction Result")
        
        if risk_percent >= 50:
            st.markdown(f"""
            <div class="suggestion-box">
                <h3>⚠️ High Risk Detected</h3>
                <p>The model predicts a <strong>{risk_percent:.1f}%</strong> probability of cirrhosis.</p>
            </div>
            """, unsafe_allow_html=True)
            
            st.markdown("### 🩺 Clinical Suggestions for Cirrhosis")
            with st.expander("Click to view treatment & management advice", expanded=True):
                st.markdown("""
                **1. Etiological Treatment:**
                *   **AIH:** Optimize immunosuppressive therapy (e.g., Prednisone/Azathioprine) to maintain biochemical remission.
                *   **PBC/PSC:** Continue Ursodeoxycholic Acid (UDCA).
                
                **2. Surveillance for Complications:**
                *   **Varices:** Perform EGD (Gastroscopy) to screen for esophageal varices. Use non-selective beta-blockers (NSBB) if indicated.
                *   **HCC Screening:** Liver ultrasound + AFP every 6 months.
                
                **3. General Management:**
                *   **Diet:** High protein (unless encephalopathy present), low sodium (if ascites present).
                *   **Lifestyle:** Strict abstinence from alcohol. Avoid hepatotoxic drugs (e.g., NSAIDs).
                """)
        
        else:
            st.markdown(f"""
            <div class="normal-box">
                <h3>✅ Low Risk</h3>
                <p>The model predicts a <strong>{risk_percent:.1f}%</strong> probability of cirrhosis.</p>
            </div>
            """, unsafe_allow_html=True)
            st.markdown("""
            **Recommendation:**
            *   Continue regular follow-up and monitoring of liver biochemistry.
            *   Monitor SWE (stiffness) trends annually.
            """)

else:
    # Initial State
    st.info("👈 Please input patient data in the sidebar and click **'Run Prediction'**.")
    st.image("https://img.icons8.com/clouds/400/000000/medical-doctor.png", width=300)

# ---------------- Footer ----------------
st.markdown("---")
st.caption("Disclaimer: This tool is for research and educational purposes only. It is based on a machine learning model trained on specific AILD data and should not replace professional medical diagnosis.")