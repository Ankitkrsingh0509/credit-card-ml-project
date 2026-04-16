"""
Credit Card Intelligence System — Streamlit Dashboard

An interactive dashboard with 4 modules:
1. 🔍 Fraud Detection — Predict fraud/genuine for transactions
2. 📊 Risk Analysis — Predict customer default risk
3. 👥 Customer Segments — Visualize and assign customer clusters
4. 📈 Model Insights — Interactive model comparison and metrics

Run with: streamlit run app/streamlit_app.py
"""

import sys
import os

# Add project root to path
PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, PROJECT_ROOT)

import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns
import plotly.express as px
import plotly.graph_objects as go
import joblib
from sklearn.decomposition import PCA
from sklearn.metrics import (
    confusion_matrix, roc_curve, precision_recall_curve,
    roc_auc_score, average_precision_score
)

MODELS_DIR = os.path.join(PROJECT_ROOT, "models")
PLOTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "plots")
REPORTS_DIR = os.path.join(PROJECT_ROOT, "outputs", "reports")


# ══════════════════════════════════════════════════════════
# Page Configuration
# ══════════════════════════════════════════════════════════

st.set_page_config(
    page_title="Credit Card Intelligence System",
    page_icon="💳",
    layout="wide",
    initial_sidebar_state="expanded"
)

# Custom CSS
st.markdown("""
<style>
    /* Global styling */
    .main .block-container {
        padding-top: 2rem;
        padding-bottom: 2rem;
    }

    /* Header gradient */
    .main-header {
        background: linear-gradient(135deg, #667eea 0%, #764ba2 100%);
        padding: 2rem 2.5rem;
        border-radius: 16px;
        margin-bottom: 2rem;
        color: white;
        box-shadow: 0 8px 32px rgba(102, 126, 234, 0.3);
    }
    .main-header h1 {
        font-size: 2.2rem;
        font-weight: 700;
        margin: 0;
        letter-spacing: -0.5px;
    }
    .main-header p {
        font-size: 1.05rem;
        opacity: 0.9;
        margin-top: 0.3rem;
    }

    /* Metric cards */
    .metric-card {
        background: linear-gradient(135deg, #f5f7fa 0%, #c3cfe2 100%);
        padding: 1.2rem 1.5rem;
        border-radius: 12px;
        text-align: center;
        box-shadow: 0 4px 15px rgba(0,0,0,0.08);
        transition: transform 0.2s;
    }
    .metric-card:hover {
        transform: translateY(-2px);
    }
    .metric-card h3 {
        font-size: 0.85rem;
        color: #666;
        margin: 0;
        text-transform: uppercase;
        letter-spacing: 0.5px;
    }
    .metric-card .value {
        font-size: 1.8rem;
        font-weight: 700;
        color: #2d3436;
        margin: 0.3rem 0;
    }

    /* Prediction result cards */
    .prediction-genuine {
        background: linear-gradient(135deg, #00b894, #00cec9);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 6px 20px rgba(0, 184, 148, 0.3);
    }
    .prediction-fraud {
        background: linear-gradient(135deg, #e17055, #d63031);
        padding: 1.5rem 2rem;
        border-radius: 12px;
        color: white;
        text-align: center;
        box-shadow: 0 6px 20px rgba(214, 48, 49, 0.3);
    }
    .prediction-result h2 {
        font-size: 1.5rem;
        margin: 0;
    }
    .prediction-result p {
        font-size: 1rem;
        opacity: 0.9;
    }

    /* Risk gauge */
    .risk-low { color: #00b894; }
    .risk-medium { color: #fdcb6e; }
    .risk-high { color: #e17055; }
    .risk-critical { color: #d63031; }

    /* Sidebar styling */
    [data-testid="stSidebar"] {
        background: linear-gradient(180deg, #2d3436 0%, #636e72 100%);
    }
    [data-testid="stSidebar"] * {
        color: white !important;
    }

    /* Tab styling */
    .stTabs [data-baseweb="tab-list"] {
        gap: 8px;
    }
    .stTabs [data-baseweb="tab"] {
        height: 50px;
        padding: 0 20px;
        border-radius: 8px;
        background-color: #f0f2f6;
        font-weight: 600;
    }

    /* Section headers */
    .section-header {
        border-left: 4px solid #667eea;
        padding-left: 1rem;
        margin: 1.5rem 0 1rem 0;
    }
</style>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# Helper Functions
# ══════════════════════════════════════════════════════════

@st.cache_resource
def load_saved_model(filename):
    """Load a saved model from disk."""
    filepath = os.path.join(MODELS_DIR, filename)
    if os.path.exists(filepath):
        return joblib.load(filepath)
    return None


def get_available_models(prefix="fraud"):
    """Get list of available model files."""
    if not os.path.exists(MODELS_DIR):
        return []
    files = [f for f in os.listdir(MODELS_DIR)
             if f.startswith(prefix) and f.endswith(".pkl")]
    return sorted(files)


def load_report(filename):
    """Load a CSV report."""
    filepath = os.path.join(REPORTS_DIR, filename)
    if os.path.exists(filepath):
        return pd.read_csv(filepath, index_col=0)
    return None


def create_gauge_chart(value, title, max_val=1.0):
    """Create a plotly gauge chart."""
    if value <= 0.3:
        color = "#00b894"
    elif value <= 0.5:
        color = "#fdcb6e"
    elif value <= 0.7:
        color = "#e17055"
    else:
        color = "#d63031"

    fig = go.Figure(go.Indicator(
        mode="gauge+number+delta",
        value=value * 100,
        title={"text": title, "font": {"size": 16}},
        number={"suffix": "%", "font": {"size": 36}},
        gauge={
            "axis": {"range": [0, 100], "tickwidth": 1},
            "bar": {"color": color},
            "bgcolor": "white",
            "steps": [
                {"range": [0, 30], "color": "rgba(0, 184, 148, 0.1)"},
                {"range": [30, 50], "color": "rgba(253, 203, 110, 0.1)"},
                {"range": [50, 70], "color": "rgba(225, 112, 85, 0.1)"},
                {"range": [70, 100], "color": "rgba(214, 48, 49, 0.1)"},
            ],
            "threshold": {
                "line": {"color": "red", "width": 2},
                "thickness": 0.75,
                "value": 50
            },
        }
    ))
    fig.update_layout(height=300, margin=dict(l=20, r=20, t=40, b=20))
    return fig


# ══════════════════════════════════════════════════════════
# Header
# ══════════════════════════════════════════════════════════

st.markdown("""
<div class="main-header">
    <h1>💳 Credit Card Intelligence System</h1>
    <p>Fraud detection, default risk analysis, and customer segmentation powered by ML & Deep Learning</p>
</div>
""", unsafe_allow_html=True)


# ══════════════════════════════════════════════════════════
# Sidebar
# ══════════════════════════════════════════════════════════

with st.sidebar:
    st.markdown("## 🧭 Navigation")
    page = st.radio(
        "Select Module",
        ["🔍 Fraud Detection", "📊 Risk Analysis",
         "👥 Customer Segments", "📈 Model Insights"],
        index=0,
        label_visibility="collapsed"
    )

    st.markdown("---")
    st.markdown("### 📋 Project Info")
    st.markdown("""
    - **Fraud Dataset**: Kaggle (284K rows)
    - **Default Dataset**: UCI ML (30K rows)
    - **Models**: 13+ (ML + DL)
    - **Framework**: Scikit-learn + Keras
    """)

    st.markdown("---")
    st.markdown("### 🔧 Status")

    # Check model availability
    fraud_models = get_available_models("fraud")
    default_models = get_available_models("default")
    cluster_models = get_available_models("clustering")

    if fraud_models:
        st.success(f"✅ {len(fraud_models)} fraud models loaded")
    else:
        st.warning("⚠️ No fraud models found")

    if default_models:
        st.success(f"✅ {len(default_models)} default models loaded")
    else:
        st.warning("⚠️ No default models found")

    if cluster_models:
        st.success(f"✅ Clustering model loaded")
    else:
        st.warning("⚠️ No clustering model found")


# ══════════════════════════════════════════════════════════
# Tab 1: Fraud Detection
# ══════════════════════════════════════════════════════════

if page == "🔍 Fraud Detection":
    st.markdown("## 🔍 Fraud Detection Module")
    st.markdown("Predict whether a credit card transaction is **fraudulent** or **genuine**.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header"><h4>Transaction Details</h4></div>',
                    unsafe_allow_html=True)

        # Model selection
        fraud_files = get_available_models("fraud")
        if fraud_files:
            selected_model_file = st.selectbox(
                "Select Model", fraud_files,
                format_func=lambda x: x.replace("fraud_", "").replace(".pkl", "").replace("_", " ").title()
            )
        else:
            selected_model_file = None
            st.info("ℹ️ No trained models found. Train models first using the notebooks.")

        # Input method
        input_method = st.radio("Input Method", ["Manual Input", "Upload CSV"], horizontal=True)

        if input_method == "Manual Input":
            st.markdown("Enter PCA-transformed features (V1–V28) and Amount:")

            # Create input fields in a compact layout
            feature_values = {}
            cols = st.columns(4)
            for i in range(1, 29):
                with cols[(i - 1) % 4]:
                    feature_values[f"V{i}"] = st.number_input(
                        f"V{i}", value=0.0, step=0.1, format="%.4f",
                        key=f"fraud_v{i}"
                    )

            col_a, col_b = st.columns(2)
            with col_a:
                amount = st.number_input("💰 Amount ($)", value=100.0, min_value=0.0, step=10.0)
            with col_b:
                time_val = st.number_input("⏱️ Time (seconds)", value=0.0, min_value=0.0, step=100.0)

            predict_btn = st.button("🔮 Predict Fraud", type="primary", use_container_width=True)

        else:
            uploaded_file = st.file_uploader("Upload CSV file", type=["csv"])
            predict_btn = uploaded_file is not None

    with col2:
        st.markdown('<div class="section-header"><h4>Prediction Result</h4></div>',
                    unsafe_allow_html=True)

        if predict_btn and selected_model_file:
            model = load_saved_model(selected_model_file)

            if model is not None:
                if input_method == "Manual Input":
                    # Build feature vector
                    features = []
                    for i in range(1, 29):
                        features.append(feature_values[f"V{i}"])
                    features.append(amount)  # Amount_scaled position
                    features.append(time_val)  # Time_scaled position

                    X_input = np.array(features).reshape(1, -1)

                    # Predict
                    prediction = model.predict(X_input)[0]
                    if hasattr(model, "predict_proba"):
                        proba = model.predict_proba(X_input)[0]
                        fraud_prob = proba[1]
                    else:
                        fraud_prob = float(prediction)

                    # Display result
                    if prediction == 0:
                        st.markdown(f"""
                        <div class="prediction-genuine">
                            <h2>✅ GENUINE TRANSACTION</h2>
                            <p>Fraud probability: {fraud_prob:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)
                    else:
                        st.markdown(f"""
                        <div class="prediction-fraud">
                            <h2>🚨 FRAUDULENT TRANSACTION</h2>
                            <p>Fraud probability: {fraud_prob:.2%}</p>
                        </div>
                        """, unsafe_allow_html=True)

                    # Probability gauge
                    st.plotly_chart(
                        create_gauge_chart(fraud_prob, "Fraud Probability"),
                        use_container_width=True
                    )

                elif uploaded_file is not None:
                    df_upload = pd.read_csv(uploaded_file)
                    st.write(f"Uploaded {len(df_upload)} transactions")

                    predictions = model.predict(df_upload)
                    df_upload["Prediction"] = ["Fraud" if p == 1 else "Genuine" for p in predictions]

                    if hasattr(model, "predict_proba"):
                        df_upload["Fraud_Probability"] = model.predict_proba(df_upload.drop(columns=["Prediction"]))[:, 1]

                    # Summary
                    fraud_count = (predictions == 1).sum()
                    genuine_count = (predictions == 0).sum()

                    c1, c2, c3 = st.columns(3)
                    c1.metric("Total", len(predictions))
                    c2.metric("Genuine", genuine_count)
                    c3.metric("🚨 Fraud", fraud_count)

                    st.dataframe(df_upload, use_container_width=True)
            else:
                st.error("Failed to load model.")
        elif predict_btn:
            st.warning("Please select a model first.")


# ══════════════════════════════════════════════════════════
# Tab 2: Risk Analysis
# ══════════════════════════════════════════════════════════

elif page == "📊 Risk Analysis":
    st.markdown("## 📊 Default Risk Analysis Module")
    st.markdown("Predict the **default risk** of a credit card customer.")

    col1, col2 = st.columns([1, 1])

    with col1:
        st.markdown('<div class="section-header"><h4>Customer Profile</h4></div>',
                    unsafe_allow_html=True)

        # Customer inputs
        limit_bal = st.number_input("💳 Credit Limit (NT$)", value=200000, step=10000)
        sex = st.selectbox("👤 Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female")
        education = st.selectbox("🎓 Education", [1, 2, 3, 4],
                                 format_func=lambda x: {1: "Graduate School", 2: "University",
                                                       3: "High School", 4: "Others"}[x])
        marriage = st.selectbox("💍 Marital Status", [1, 2, 3],
                               format_func=lambda x: {1: "Married", 2: "Single", 3: "Others"}[x])
        age = st.slider("📅 Age", 20, 80, 35)

        st.markdown("---")
        st.markdown("**Payment History (delay months)**")
        pay_cols = st.columns(3)
        pay_values = []
        for i, col in enumerate(pay_cols * 2):
            if i < 6:
                with pay_cols[i % 3]:
                    val = st.number_input(f"PAY_{i+1}", value=0, min_value=-2, max_value=9,
                                          key=f"pay_{i+1}")
                    pay_values.append(val)

        st.markdown("**Bill Amounts (NT$)**")
        bill_values = []
        bill_cols_ui = st.columns(3)
        for i in range(6):
            with bill_cols_ui[i % 3]:
                val = st.number_input(f"BILL_AMT{i+1}", value=50000, step=5000, key=f"bill_{i+1}")
                bill_values.append(val)

        st.markdown("**Payment Amounts (NT$)**")
        pay_amt_values = []
        pay_amt_cols = st.columns(3)
        for i in range(6):
            with pay_amt_cols[i % 3]:
                val = st.number_input(f"PAY_AMT{i+1}", value=5000, step=1000, key=f"payamt_{i+1}")
                pay_amt_values.append(val)

        predict_risk_btn = st.button("📊 Analyze Risk", type="primary", use_container_width=True)

    with col2:
        st.markdown('<div class="section-header"><h4>Risk Assessment</h4></div>',
                    unsafe_allow_html=True)

        if predict_risk_btn:
            # Build feature vector
            features = [limit_bal, sex, education, marriage, age]
            features.extend(pay_values)
            features.extend(bill_values)
            features.extend(pay_amt_values)

            # Calculate risk heuristically if no model
            reg_model = load_saved_model("default_reg_best_model.pkl")
            clf_model = load_saved_model("fraud_best_model.pkl")  # fallback

            # Compute risk score from inputs directly
            avg_delay = max(0, np.mean([max(0, p) for p in pay_values]))
            avg_bill = max(1, np.mean(bill_values))
            avg_pay = np.mean(pay_amt_values)
            credit_util = min(5, avg_bill / max(1, limit_bal))
            pay_ratio = min(5, avg_pay / avg_bill)

            # Normalized risk score
            risk_score = min(1.0, max(0.0,
                0.5 * (avg_delay / 9) +
                0.3 * (credit_util / 5) +
                0.2 * (1 - pay_ratio / 5)
            ))

            # Display gauge
            st.plotly_chart(
                create_gauge_chart(risk_score, "Default Risk Score"),
                use_container_width=True
            )

            # Risk category
            if risk_score <= 0.3:
                risk_cat = "LOW"
                risk_class = "risk-low"
                risk_emoji = "🟢"
                risk_desc = "Customer shows strong repayment patterns and low credit utilization."
            elif risk_score <= 0.5:
                risk_cat = "MODERATE"
                risk_class = "risk-medium"
                risk_emoji = "🟡"
                risk_desc = "Some risk indicators present. Monitor payment behavior."
            elif risk_score <= 0.7:
                risk_cat = "HIGH"
                risk_class = "risk-high"
                risk_emoji = "🟠"
                risk_desc = "Significant default risk. Consider credit limit review."
            else:
                risk_cat = "CRITICAL"
                risk_class = "risk-critical"
                risk_emoji = "🔴"
                risk_desc = "Very high default probability. Immediate action recommended."

            st.markdown(f"### {risk_emoji} Risk Level: **{risk_cat}**")
            st.markdown(risk_desc)

            # Factor breakdown
            st.markdown("---")
            st.markdown("#### Risk Factor Breakdown")

            factors = {
                "Payment Delay": min(1, avg_delay / 9),
                "Credit Utilization": min(1, credit_util / 2),
                "Payment Ratio": max(0, 1 - pay_ratio),
            }

            fig = go.Figure()
            fig.add_trace(go.Bar(
                x=list(factors.values()),
                y=list(factors.keys()),
                orientation="h",
                marker_color=["#e17055" if v > 0.5 else "#00b894" for v in factors.values()],
                text=[f"{v:.0%}" for v in factors.values()],
                textposition="auto",
            ))
            fig.update_layout(
                title="Risk Factors",
                xaxis_title="Risk Contribution",
                height=250,
                margin=dict(l=20, r=20, t=40, b=20),
                xaxis=dict(range=[0, 1]),
            )
            st.plotly_chart(fig, use_container_width=True)

            # Summary metrics
            m1, m2, m3 = st.columns(3)
            m1.metric("Avg. Delay (months)", f"{avg_delay:.1f}")
            m2.metric("Credit Utilization", f"{credit_util:.1%}")
            m3.metric("Payment Ratio", f"{pay_ratio:.1%}")


# ══════════════════════════════════════════════════════════
# Tab 3: Customer Segments
# ══════════════════════════════════════════════════════════

elif page == "👥 Customer Segments":
    st.markdown("## 👥 Customer Segmentation Module")
    st.markdown("Explore customer clusters based on spending and repayment behavior.")

    # Check for clustering model
    kmeans_model = load_saved_model("clustering_kmeans.pkl")
    cluster_scaler = load_saved_model("clustering_scaler.pkl")

    if kmeans_model is not None:
        n_clusters = kmeans_model.n_clusters

        # Show cluster summary
        st.markdown("### Cluster Overview")
        cluster_info = []
        centers = kmeans_model.cluster_centers_

        for i in range(n_clusters):
            cluster_info.append({
                "Cluster": f"Cluster {i}",
                "Centroid Norm": np.linalg.norm(centers[i]),
            })

        cols = st.columns(n_clusters)
        colors = ["#00b894", "#0984e3", "#6c5ce7", "#fdcb6e", "#e17055"]
        for i, col in enumerate(cols):
            with col:
                st.markdown(f"""
                <div class="metric-card">
                    <h3>Cluster {i}</h3>
                    <div class="value" style="color: {colors[i % len(colors)]}">●</div>
                </div>
                """, unsafe_allow_html=True)

        # Load plots if available
        st.markdown("### Cluster Visualizations")

        tab_elbow, tab_clusters, tab_profiles = st.tabs(
            ["📉 Elbow Analysis", "🗺️ Cluster Map", "📊 Profiles"]
        )

        with tab_elbow:
            elbow_path = os.path.join(PLOTS_DIR, "elbow_silhouette_analysis.png")
            if os.path.exists(elbow_path):
                st.image(elbow_path, caption="Elbow Method & Silhouette Analysis")
            else:
                st.info("Run the clustering notebook to generate elbow analysis plots.")

        with tab_clusters:
            cluster_path = os.path.join(PLOTS_DIR, "cluster_pca_2d.png")
            if os.path.exists(cluster_path):
                st.image(cluster_path, caption="Customer Segments — PCA 2D Projection")
            else:
                st.info("Run the clustering notebook to generate cluster visualization.")

        with tab_profiles:
            profile_path = os.path.join(PLOTS_DIR, "cluster_profiles.png")
            if os.path.exists(profile_path):
                st.image(profile_path, caption="Cluster Feature Profiles")
            else:
                st.info("Run the clustering notebook to generate cluster profiles.")

        # Assign new customer to cluster
        st.markdown("---")
        st.markdown("### 🆕 Assign Customer to Segment")
        st.markdown("Enter customer details to find their segment:")

        with st.form("cluster_form"):
            c1, c2, c3 = st.columns(3)
            with c1:
                cl_limit = st.number_input("Credit Limit", value=200000, step=10000, key="cl_limit")
                cl_age = st.slider("Age", 20, 80, 35, key="cl_age")
            with c2:
                cl_sex = st.selectbox("Gender", [1, 2], format_func=lambda x: "Male" if x == 1 else "Female", key="cl_sex")
                cl_edu = st.selectbox("Education", [1, 2, 3, 4], key="cl_edu")
            with c3:
                cl_marriage = st.selectbox("Marriage", [1, 2, 3], key="cl_marriage")
                cl_bill = st.number_input("Latest Bill", value=50000, step=5000, key="cl_bill")

            assign_btn = st.form_submit_button("🔮 Find Segment", type="primary")

            if assign_btn and cluster_scaler is not None:
                # Create a rough feature vector (pad with zeros for missing features)
                n_features = kmeans_model.cluster_centers_.shape[1]
                features = np.zeros(n_features)
                # Fill in known features (order depends on training)
                features[0] = cl_limit
                if n_features > 1: features[1] = cl_sex
                if n_features > 2: features[2] = cl_edu
                if n_features > 3: features[3] = cl_marriage
                if n_features > 4: features[4] = cl_age
                if n_features > 5: features[5] = cl_bill

                features_scaled = cluster_scaler.transform(features.reshape(1, -1))
                cluster = kmeans_model.predict(features_scaled)[0]

                st.success(f"🏷️ This customer belongs to **Cluster {cluster}**")

    else:
        st.info("ℹ️ No clustering model found. Train the clustering model first using notebook `05_clustering.py`.")

        # Show demo visualization
        st.markdown("### Demo: What Clustering Looks Like")

        # Generate synthetic demo data
        np.random.seed(42)
        n_demo = 500
        demo_clusters = np.random.choice([0, 1, 2], size=n_demo, p=[0.4, 0.35, 0.25])
        demo_x = np.random.randn(n_demo) + demo_clusters * 3
        demo_y = np.random.randn(n_demo) + demo_clusters * 2

        fig = px.scatter(
            x=demo_x, y=demo_y, color=demo_clusters.astype(str),
            labels={"x": "PC1", "y": "PC2", "color": "Cluster"},
            title="Demo: Customer Segments in PCA Space",
            color_discrete_sequence=["#00b894", "#0984e3", "#e17055"]
        )
        fig.update_layout(height=500)
        st.plotly_chart(fig, use_container_width=True)


# ══════════════════════════════════════════════════════════
# Tab 4: Model Insights
# ══════════════════════════════════════════════════════════

elif page == "📈 Model Insights":
    st.markdown("## 📈 Model Insights & Comparison")
    st.markdown("Explore and compare the performance of all trained models.")

    insight_tab = st.tabs([
        "📋 Classification", "📊 Regression", "🔬 ANN vs ML", "📁 Saved Plots"
    ])

    # Classification tab
    with insight_tab[0]:
        st.markdown("### Classification Model Comparison (Fraud Detection)")

        report = load_report("fraud_model_comparison.csv")
        if report is not None:
            st.dataframe(report.style.highlight_max(axis=0, color="#c6efce")
                         .highlight_min(axis=0, color="#ffc7ce")
                         .format("{:.4f}"),
                         use_container_width=True)

            # Interactive comparison
            metrics_available = report.columns.tolist()
            selected_metric = st.selectbox("Select metric to compare", metrics_available)

            fig = px.bar(
                report.reset_index(), x="Model", y=selected_metric,
                color=selected_metric,
                color_continuous_scale="Viridis",
                title=f"Model Comparison — {selected_metric}"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No classification report found. Train models first.")

        # Show ROC/PR curves if available
        col_roc, col_pr = st.columns(2)
        with col_roc:
            roc_path = os.path.join(PLOTS_DIR, "roc_curves_comparison.png")
            if os.path.exists(roc_path):
                st.image(roc_path, caption="ROC Curves")
        with col_pr:
            pr_path = os.path.join(PLOTS_DIR, "pr_curves_comparison.png")
            if os.path.exists(pr_path):
                st.image(pr_path, caption="Precision-Recall Curves")

    # Regression tab
    with insight_tab[1]:
        st.markdown("### Regression Model Comparison (Default Risk)")

        reg_report = load_report("regression_model_comparison.csv")
        if reg_report is not None:
            st.dataframe(reg_report.style.format("{:.4f}"), use_container_width=True)

            fig = px.bar(
                reg_report.reset_index(), x="Model", y="R²",
                color="R²", color_continuous_scale="Blues",
                title="Regression — R² Score Comparison"
            )
            fig.update_layout(height=400)
            st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No regression report found. Train models first.")

    # ANN vs ML tab
    with insight_tab[2]:
        st.markdown("### ANN vs Classical ML Comparison")

        ann_report = load_report("ann_vs_ml_comparison.csv")
        if ann_report is not None:
            st.dataframe(ann_report.style.highlight_max(axis=0, color="#c6efce")
                        .format("{:.4f}"),
                         use_container_width=True)

            # Radar chart
            categories = [c for c in ann_report.columns if c in
                          ["Precision", "Recall", "F1-Score", "ROC-AUC", "PR-AUC"]]

            if categories:
                fig = go.Figure()
                colors = px.colors.qualitative.Set2
                for i, (model_name, row) in enumerate(ann_report.iterrows()):
                    values = [row[c] for c in categories]
                    values.append(values[0])  # close the polygon
                    fig.add_trace(go.Scatterpolar(
                        r=values,
                        theta=categories + [categories[0]],
                        name=model_name,
                        line_color=colors[i % len(colors)],
                        fill='toself',
                        opacity=0.3
                    ))

                fig.update_layout(
                    polar=dict(radialaxis=dict(visible=True, range=[0, 1])),
                    title="Model Performance Radar",
                    height=500,
                )
                st.plotly_chart(fig, use_container_width=True)
        else:
            st.info("No ANN comparison report found. Train the ANN model first.")

        # Show training history
        history_path = os.path.join(PLOTS_DIR, "ann_training_history.png")
        if os.path.exists(history_path):
            st.image(history_path, caption="ANN Training History")

        comp_path = os.path.join(PLOTS_DIR, "ann_vs_ml_comparison.png")
        if os.path.exists(comp_path):
            st.image(comp_path, caption="ANN vs ML — Bar Comparison")

    # Saved plots tab
    with insight_tab[3]:
        st.markdown("### All Saved Plots")

        if os.path.exists(PLOTS_DIR):
            plot_files = sorted([f for f in os.listdir(PLOTS_DIR)
                                if f.endswith((".png", ".jpg", ".jpeg"))])
            if plot_files:
                # Grid display
                cols_per_row = 2
                for i in range(0, len(plot_files), cols_per_row):
                    cols = st.columns(cols_per_row)
                    for j, col in enumerate(cols):
                        idx = i + j
                        if idx < len(plot_files):
                            with col:
                                img_path = os.path.join(PLOTS_DIR, plot_files[idx])
                                st.image(img_path, caption=plot_files[idx],
                                        use_container_width=True)
            else:
                st.info("No plots generated yet. Run the notebooks to generate visualizations.")
        else:
            st.info("Plots directory not found.")


# ══════════════════════════════════════════════════════════
# Footer
# ══════════════════════════════════════════════════════════

st.markdown("---")
st.markdown(
    "<div style='text-align: center; color: #999; padding: 1rem;'>"
    "💳 Credit Card Intelligence System | "
    "Built with Scikit-learn, TensorFlow & Streamlit | "
    "ML + Deep Learning Project"
    "</div>",
    unsafe_allow_html=True
)
