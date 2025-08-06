import streamlit as st
import pandas as pd
import joblib
import plotly.express as px
import shap
import matplotlib.pyplot as plt
import numpy as np
import networkx as nx
import os
from datetime import datetime

# --- Page Configuration ---
st.set_page_config(
    page_title="AI-Powered Fraud Detection Dashboard",
    page_icon="🛡️",
    layout="wide",
    initial_sidebar_state="expanded"
)

# --- Sidebar: User Guide only ---
with st.sidebar:
    st.title("🛡️ User Guide")
    st.markdown(
        """
        **Dashboard Features:**  
        - Analyze single transactions with threshold tuning, attribution, and feedback  
        - Batch prediction with cost-aware threshold optimization  
        - Explaining results with SHAP  
        - Monitor fraud and concept drift  
        - Visualize suspicious transaction networks  
        """
    )
    st.markdown("---")
    st.info("All features run locally, no external API needed.")

# --- Load model and data ---
@st.cache_resource
def load_model_and_data():
    try:
        model = joblib.load('api/fraud_model_xgboost.pkl')
        data = pd.read_csv('data/Fraud_Analysis_Dataset.csv')
        return model, data
    except Exception as e:
        st.error(f"Failed to load model or data: {e}")
        st.stop()

model, df = load_model_and_data()

# --- Feature engineering function ---
def feature_engineering(df_input):
    df_copy = df_input.copy()
    df_copy['orig_balance_error'] = df_copy['oldbalanceOrg'] - df_copy['amount'] - df_copy['newbalanceOrig']
    df_copy['dest_balance_error'] = df_copy['oldbalanceDest'] + df_copy['amount'] - df_copy['newbalanceDest']
    df_copy['empties_account'] = (df_copy['newbalanceOrig'] == 0).astype(int)
    df_copy = pd.get_dummies(df_copy, columns=['type'], prefix='type', drop_first=True)
    for col in model.feature_names_in_:
        if col not in df_copy.columns:
            df_copy[col] = 0
    return df_copy[model.feature_names_in_]

# --- Feedback / audit log helper ---
FEEDBACK_CSV = "feedback_log.csv"
def record_feedback(data_row, prob, thresh, decision, feedback, extra_info=None):
    rec = data_row.copy()
    rec["Fraud_Prob"] = prob
    rec["Threshold"] = thresh
    rec["Fraud_Flag"] = decision
    rec["User_Feedback"] = feedback
    rec["Timestamp"] = datetime.now().isoformat()
    if extra_info:
        for k, v in extra_info.items():
            rec[k] = v
    rec = pd.DataFrame([rec])
    if os.path.exists(FEEDBACK_CSV):
        old = pd.read_csv(FEEDBACK_CSV)
        rec = pd.concat([old, rec], ignore_index=True)
    rec.to_csv(FEEDBACK_CSV, index=False)

# --- Fraud attribution logic ---
def get_fraud_method(row):
    tx_type = row['type']
    amt = row['amount']
    emptied = row['newbalanceOrig'] == 0
    recipient_new = row['newbalanceDest']
    if tx_type == "TRANSFER":
        if emptied and recipient_new > 0:
            method = "Credential Hacking"
            desc = "An attacker stole user credentials and emptied the account by moving funds to a mule account."
        elif amt > 100000:
            method = "Phishing"
            desc = "Likely phishing: victim was tricked into transferring a large sum or divulging credentials."
        else:
            method = "Account Takeover"
            desc = "Account details compromised, funds transferred to unauthorized accounts."
    elif tx_type == "CASH_OUT":
        if emptied:
            method = "Account Takeover"
            desc = "Accessed account to withdraw all funds, usually at ATMs or via intermediaries."
        else:
            method = "Credential Compromise"
            desc = "Funds withdrawn fraudulently, perhaps in smaller amounts to avoid detection."
    elif tx_type == "PAYMENT":
        method = "Invoice/Payment Fraud"
        desc = "Fake payments initiated, exploiting invoice/payment mechanisms after account compromise."
    elif tx_type == "DEBIT":
        method = "Malware / Bot Attack"
        desc = "Multiple fraudulent debits triggered by malware or automated bots."
    else:
        method = "Unknown / Social Engineering"
        desc = "Commonly involves social engineering tactics; further investigation needed."
    return method, desc

# --- Initialize session state for persistent analysis ---
if "analyzed_data" not in st.session_state:
    st.session_state.analyzed_data = None

# --- Single Transaction Analysis Section ---
st.header("🔎 Analyze Single Transaction")

with st.expander("Enter Transaction Details", expanded=True):
    col1, col2, col3 = st.columns(3)
    with col1:
        tx_type = st.selectbox("Type", ['TRANSFER', 'CASH_OUT', 'DEBIT', 'PAYMENT', 'CASH_IN'])
        amount = st.number_input("Amount", min_value=0.0, max_value=1_000_000_000.0, value=0.0, step=100.0)
    with col2:
        oldbalanceOrig = st.number_input("Origin Balance Before", min_value=0.0, max_value=1_000_000_000.0, value=0.0, step=1000.0)
        newbalanceOrig = st.number_input("Origin Balance After", min_value=0.0, max_value=1_000_000_000.0, value=0.0, step=1000.0)
    with col3:
        oldbalanceDest = st.number_input("Destination Balance Before", min_value=0.0, max_value=1_000_000_000.0, value=0.0, step=1000.0)
        newbalanceDest = st.number_input("Destination Balance After", min_value=0.0, max_value=1_000_000_000.0, value=0.0, step=1000.0)
    analyze_btn = st.button("Analyze Transaction", use_container_width=True)

# -- On button press, store the analysis in session state --
if analyze_btn:
    input_row = {
        'type': tx_type,
        'amount': amount,
        'oldbalanceOrg': oldbalanceOrig,
        'newbalanceOrig': newbalanceOrig,
        'oldbalanceDest': oldbalanceDest,
        'newbalanceDest': newbalanceDest,
        'nameOrig': 'C123',
        'nameDest': 'C456',
        'step': 1,
        'isFraud': 0
    }
    input_df = pd.DataFrame([input_row])
    feat = feature_engineering(input_df)
    proba = model.predict_proba(feat)[0, 1]
    st.session_state.analyzed_data = {
        "input_row": input_row,
        "feat": feat,
        "proba": proba,
        "amount": amount,
        "tx_type": tx_type,
        "oldbalanceOrig": oldbalanceOrig,
        "newbalanceOrig": newbalanceOrig,
        "oldbalanceDest": oldbalanceDest,
        "newbalanceDest": newbalanceDest
    }

# -- Always show slider and results if session state analysis exists --
if st.session_state.analyzed_data is not None:
    analyzed = st.session_state.analyzed_data
    proba = analyzed["proba"]

    st.markdown(f"**Predicted Fraud Probability:** `{proba:.2%}`")
    st.markdown("#### False Positive Dilemma")
    st.info(
        "Adjust the fraud threshold below to explore the classic false positive dilemma:\n"
        "- Lower threshold: Catches more potential fraud but increases false alarms (good transactions flagged as fraud).\n"
        "- Higher threshold: Reduces false alarms but increases risk of missing true frauds.\n\n"
        "Use the slider to find the best fit for your business needs."
    )

    thr = st.slider(
        "Fraud Threshold", min_value=0.0, max_value=1.0, value=0.5, step=0.01, key="dilemma_thr"
    )
    pred = int(proba > thr)

    if pred:
        st.error(f"🚨 **Fraud Detected!** Probability exceeds threshold {thr:.2f}.")
    else:
        st.success(f"✅ Transaction seems Legitimate at threshold {thr:.2f}.")

    # Recommendations & Next Steps
    st.markdown("### Recommendations & Next Steps")
    if pred:
        st.markdown(
            "- Review this transaction carefully and escalate to fraud investigation team.\n"
            "- Apply additional identity verification checks on the associated customer.\n"
            "- Monitor related accounts and recent transactions for suspicious activity.\n"
            "- Temporarily restrict fund transfers or withdrawals on the account pending review.\n"
            "- Educate the customer on safe practices, such as not sharing OTPs or passwords.\n"
            "- Consider adjusting fraud detection thresholds if false positives are frequent.\n"
            "- Prepare to retrain the model if concept drift is detected in ongoing monitoring."
        )
    else:
        st.markdown(
            "- Transaction appears legitimate based on current model settings.\n"
            "- Continue monitoring account behavior for unusual patterns.\n"
            "- Maintain regular updates on fraud trends and model performance."
        )

    # Fraud attribution expandable - only if fraud detected
    if pred:
        method, desc = get_fraud_method(analyzed["input_row"])
        st.markdown("")  # spacing
        with st.expander(f"Wanna see how the fraud was executed? (⯈ {method})"):
            st.markdown(f"**Cause:** {method}")
            st.write(desc)

    # Threshold-probability visualization
    import plotly.graph_objs as go
    fig = go.Figure()
    fig.add_shape(type='line', x0=thr, x1=thr, y0=0, y1=1,
                  line=dict(color='red', width=3, dash='dash'))
    fig.add_trace(go.Scatter(
        x=[proba], y=[0.5], mode='markers+text',
        marker=dict(size=18, color='firebrick' if pred else 'green'),
        text=[f"{proba:.2%}"], textposition='top center'
    ))
    fig.update_layout(
        title="Threshold vs Probability",
        xaxis_title="Probability",
        yaxis=dict(showticklabels=False, range=[0, 1]),
        xaxis=dict(range=[0, 1], tickformat='.0%'),
        height=130,
        showlegend=False
    )
    st.plotly_chart(fig, use_container_width=True)

    # What-If analysis on amount
    new_amt = st.number_input(
        "What if amount was...", min_value=0.0, max_value=1_000_000_000.0, value=analyzed["amount"], step=100.0, key='whatif_amt'
    )
    if new_amt != analyzed["amount"]:
        whatif_df = pd.DataFrame([{
            'type': analyzed["tx_type"], 'amount': new_amt, 'oldbalanceOrg': analyzed["oldbalanceOrig"],
            'newbalanceOrig': analyzed["newbalanceOrig"], 'oldbalanceDest': analyzed["oldbalanceDest"],
            'newbalanceDest': analyzed["newbalanceDest"], 'isFraud': 0,
            'nameOrig': 'C123', 'nameDest': 'C456', 'step': 1
        }])
        whatif_feat = feature_engineering(whatif_df)
        whatif_proba = model.predict_proba(whatif_feat)[0, 1]
        whatif_pred = int(whatif_proba > thr)
        st.info(f"Prediction if amount changed to {new_amt:,.2f}: **{whatif_proba:.2%}** "
                f"{'🚨 Fraud' if whatif_pred else '✅ Legitimate'}")

    # Feedback buttons & logging
    col1, col2 = st.columns(2)
    feedback = None
    if col1.button("Mark as Actually Fraud", key='fb_fraud'):
        feedback = "Fraud"
    if col2.button("Mark as Actually Legitimate", key='fb_legit'):
        feedback = "Legitimate"
    if feedback:
        record_feedback(analyzed["input_row"], proba, thr, pred, feedback,
                       {'WhatIfAmount': new_amt if new_amt != analyzed["amount"] else None})
        st.success(f"Feedback '{feedback}' recorded for this transaction.")

    # Explanation summary with SHAP
    explainer = shap.Explainer(model)
    shap_values = explainer(analyzed["feat"])
    impacts = dict(zip(model.feature_names_in_, shap_values.values[0]))
    sorted_impacts = sorted(impacts.items(), key=lambda x: abs(x[1]), reverse=True)
    explanation = ' '.join([f"`{k}` {'increased' if v > 0 else 'decreased'} risk;" for k, v in sorted_impacts[:3]])
    st.info(f"Top factors influencing prediction: {explanation}")

    st.markdown(
        "<small style='color:#888'>Adjust threshold or use 'What if' to explore decision boundaries. "
        "Use feedback buttons to help improve the system continuously.</small>", unsafe_allow_html=True
    )

# --- Main dashboard title + KPIs ---
st.title("AI-Powered Fraud Detection Dashboard")
st.markdown("""
Robust system providing real-time transaction analysis, batch scoring, dynamic explanations, fraud network visualization, and concept drift monitoring.
""")

total_txn = len(df)
total_fraud = df['isFraud'].sum()
fraud_rate = total_fraud / total_txn * 100

kpi1, kpi2, kpi3, kpi4 = st.columns(4)
kpi1.metric("Total Transactions", f"{total_txn:,}")
kpi2.metric("Total Frauds", f"{total_fraud:,}")
kpi3.metric("Fraud Rate (%)", f"{fraud_rate:.2f}%")
kpi4.metric("Model Used", "XGBoost")

st.markdown("---")

# --- Tabs for analytics ---
tab1, tab2, tab3, tab4 = st.tabs([
    "📈 Visualizations",
    "🗂️ Batch Prediction",
    "🧠 Explainability",
    "📉 Concept Drift"
])

with tab1:
    st.header("Transaction & Fraud Visualizations")
    c1, c2 = st.columns(2)
    with c1:
        dt = df.groupby('type')['isFraud'].sum().reset_index()
        fig = px.bar(dt, x='type', y='isFraud', title="Fraud Count by Transaction Type", color='type')
        st.plotly_chart(fig, use_container_width=True)
    with c2:
        fig = px.box(df, x='type', y='amount', color='isFraud', log_y=True,
                     title="Transaction Amount Distribution")
        st.plotly_chart(fig, use_container_width=True)
    st.markdown("### Fraud trend over time (Concept Drift)")
    drift_data = df.groupby('step')['isFraud'].sum().reset_index()
    fig = px.line(drift_data, x='step', y='isFraud', title="Fraud Counts Over Time")
    st.plotly_chart(fig, use_container_width=True)

with tab2:
    st.header("Batch Transaction Scoring and Analysis")
    uploaded_file = st.file_uploader("Upload transactions CSV", type=["csv"])
    if uploaded_file:
        batch_df = pd.read_csv(uploaded_file)
        st.write("Preview of Uploaded Data:")
        st.dataframe(batch_df.head())
        if st.button("Run Batch Prediction"):
            feats = feature_engineering(batch_df)
            probs = model.predict_proba(feats)[:,1]
            batch_df['Pred_Probability'] = probs
            batch_df['Pred_Class'] = (probs > 0.5).astype(int)
            st.dataframe(batch_df)
            csv_data = batch_df.to_csv(index=False).encode()
            st.download_button("Download Results CSV", csv_data, "batch_results.csv")

            # --- False Positive Dilemma explicit explanation before cost plot ---
            if 'isFraud' in batch_df.columns:
                st.subheader("Cost-Aware Threshold Optimization")
                st.markdown("#### Optimizing for the False Positive Dilemma")
                st.info(
                    "Every threshold is a trade-off: lowering it catches more fraud but increases costly false alarms "
                    "(customer disruption); raising it reduces false positives but could let fraud through. "
                    "The plot below shows expected business loss at different settings—use it to pick the best threshold for your goals."
                )
                cost_fp = st.number_input("Cost of False Positive", min_value=0.0, max_value=1_000_000.0, value=10.0, step=1.0)
                cost_fn = st.number_input("Cost of False Negative", min_value=0.0, max_value=1_000_000.0, value=100.0, step=1.0)
                thresholds = np.linspace(0,1,50)
                costs = []
                y_true = batch_df['isFraud'].values
                for t in thresholds:
                    pred_classes = (batch_df['Pred_Probability'] > t).astype(int)
                    fp = ((y_true==0) & (pred_classes==1)).sum()
                    fn = ((y_true==1) & (pred_classes==0)).sum()
                    costs.append(fp*cost_fp + fn*cost_fn)
                fig = px.line(x=thresholds, y=costs, title="Expected Cost vs Threshold")
                min_cost_idx = np.argmin(costs)
                fig.add_vline(x=thresholds[min_cost_idx], line_dash='dash', line_color='red')
                st.plotly_chart(fig)
                st.markdown(f"**Recommended Threshold:** {thresholds[min_cost_idx]:.2f} minimizes expected cost.")

with tab3:
    st.header("Model Explainability")
    sample_df = df.sample(100, random_state=42)
    explainer = shap.Explainer(model)
    shap_values = explainer(feature_engineering(sample_df))
    plot_type = st.radio("Explainability Chart Type", ["Bar", "Beeswarm"], horizontal=True)
    if plot_type == "Bar":
        importance_df = pd.DataFrame({
            "Feature": model.feature_names_in_,
            "Mean |SHAP|": np.abs(shap_values.values).mean(axis=0)
        }).sort_values("Mean |SHAP|", ascending=True)
        fig, ax = plt.subplots()
        importance_df.plot.barh(x='Feature', y='Mean |SHAP|', ax=ax, legend=False)
        ax.set_title("Feature Importances (mean |SHAP|)")
        plt.tight_layout()
        st.pyplot(fig)
    else:
        plt.figure()
        shap.plots.beeswarm(shap_values, show=False)
        st.pyplot(plt.gcf())

with tab4:
    st.header("Concept Drift Monitor")
    def psi(expected, actual, bins=10):
        import numpy as np
        breaks = np.linspace(min(min(expected), min(actual)), max(max(expected), max(actual)), bins+1)
        e_percents, _ = np.histogram(expected, bins=breaks)
        a_percents, _ = np.histogram(actual, bins=breaks)
        e_percents = e_percents / e_percents.sum()
        a_percents = a_percents / a_percents.sum()
        psi_val = np.sum((e_percents - a_percents) * np.log((e_percents + 1e-9) / (a_percents + 1e-9)))
        return psi_val

    recent = df[df['step'] >= df['step'].max() - 50]['amount']
    baseline = df[df['step'] < df['step'].max() - 50]['amount']
    psi_val = psi(baseline.values, recent.values, bins=10)
    if psi_val > 0.15:
        st.warning(f"🚨 Concept drift detected! PSI (amount) = {psi_val:.3f} (consider retraining)")
    else:
        st.success(f"PSI (amount) = {psi_val:.3f}. No significant drift detected.")

    fig = px.histogram(df, x='step', color='isFraud', title="Transaction Distribution Over Time", barmode='group')
    st.plotly_chart(fig)
