
import streamlit as st
import pandas as pd
import joblib
from xgboost import XGBClassifier

st.set_page_config(page_title="MaintAI", page_icon="⚙️", layout="wide")


st.markdown("""
<style>
.stApp {
    background: #FFFFFF;
    color: #1E293B;
}
.block-container {
    max-width: 1200px;
    padding-top: 2rem;
    padding-bottom: 1.5rem;
}
h1 {
    color: #173B70 !important;
    font-size: 2.3rem !important;
    font-weight: 750 !important;
}
h2, h3 {
    color: #173B70 !important;
    font-weight: 650 !important;
}
p, label, span {
    color: #334155;
}
[data-testid="stMarkdownContainer"] p {
    line-height: 1.5;
}
[data-testid="stTabs"] {
    margin-top: 1.5rem;
}
button[data-baseweb="tab"] {
    color: #475569 !important;
    font-weight: 600 !important;
}
button[data-baseweb="tab"][aria-selected="true"] {
    color: #2563EB !important;
}
[data-testid="stForm"] {
    background: #F8FAFF;
    border: 1px solid #DCE6F5;
    border-radius: 12px;
    padding: 24px;
}
[data-testid="stNumberInput"] input,
[data-testid="stSelectbox"] div[data-baseweb="select"] > div {
    background: #FFFFFF !important;
    color: #1E293B !important;
    border: 1px solid #CBD5E1 !important;
    border-radius: 7px !important;
}
[data-testid="stNumberInput"] button {
    background: #EAF1FF !important;
    color: #2563EB !important;
}
[data-testid="stNumberInput"] button svg {
    fill: #2563EB !important;
}
.stButton > button,
.stFormSubmitButton > button {
    background: #2563EB !important;
    color: #FFFFFF !important;
    border: none !important;
    border-radius: 8px !important;
    min-height: 44px;
    font-weight: 650 !important;
    padding: 8px 22px !important;
}
.stButton > button p,
.stFormSubmitButton > button p {
    color: #FFFFFF !important;
}
.stButton > button:hover,
.stFormSubmitButton > button:hover {
    background: #174FC4 !important;
}
[data-testid="stMetric"] {
    background: #F0F7FF;
    border: 1px solid #D8E9FF;
    padding: 16px;
    border-radius: 10px;
}
[data-testid="stAlert"] {
    border-radius: 9px;
}
hr {
    border-color: #E2E8F0;
}
</style>
""", unsafe_allow_html=True)


preprocessor = joblib.load("maintai_preprocessor.pkl")
model = XGBClassifier()
model.load_model("maintai_xgb.json")

if "history" not in st.session_state:
    st.session_state.history = []

st.subheader("Predict Machine Failure")
st.write("Enter the machine's operating conditions.")

tab1, tab2, tab3 = st.tabs(["Machine Assessment", "Assessment Explanation", "Assessment History"])

with tab1:
    st.subheader("Assess a Machine")
    st.write("Enter the machine's operating details.")

    with st.form("machine_form"):
        col1, col2 = st.columns(2)

        with col1:
            machine_type_label = st.selectbox(
                "Machine Quality Type",
                ["Low Quality", "Medium Quality", "High Quality"],
                help="Select the quality category assigned to the machine."
            )

            machine_type = {
                "Low Quality": "L",
                "Medium Quality": "M",
                "High Quality": "H"
            }[machine_type_label]
            air_temp = st.number_input("Air Temperature (K)", min_value=0.0, value=300.0)
            process_temp = st.number_input("Process Temperature (K)", min_value=0.0, value=310.0)

        with col2:
            rotational_speed = st.number_input("Rotational Speed (rpm)", min_value=0, value=1500)
            torque = st.number_input("Torque (Nm)", min_value=0.0, value=40.0)
            tool_wear = st.number_input("Tool Wear (min)", min_value=0, value=100)

        submitted = st.form_submit_button("Assess Machine")

    if submitted:
        input_data = pd.DataFrame([{
            "Type": machine_type,
            "Air temperature [K]": air_temp,
            "Process temperature [K]": process_temp,
            "Rotational speed [rpm]": rotational_speed,
            "Torque [Nm]": torque,
            "Tool wear [min]": tool_wear
        }])

        processed_data = preprocessor.transform(input_data)
        prediction = int(model.predict(processed_data)[0])
        probability = float(model.predict_proba(processed_data)[0][1])

        result = {
            "Assessment": len(st.session_state.history) + 1,
            "Machine Type": machine_type,
            "Air Temperature (K)": air_temp,
            "Process Temperature (K)": process_temp,
            "Rotational Speed (rpm)": rotational_speed,
            "Torque (Nm)": torque,
            "Tool Wear (min)": tool_wear,
            "Prediction": "Potential Failure" if prediction == 1 else "No Failure Predicted",
            "Failure Probability (%)": round(probability * 100, 2)
        }

        st.session_state.history.append(result)
        st.session_state.latest_result = result

        st.divider()
        st.subheader("Assessment Result")

        if prediction == 1:
            st.error("Potential Machine Failure Predicted")
        else:
            st.success("No Machine Failure Predicted")

        st.metric("Estimated Failure Probability", f"{probability * 100:.2f}%")

        st.caption("This is a model estimate, not a guarantee of actual machine failure or safety.")

with tab2:
    st.subheader("Assessment Explanation")

    if "latest_result" not in st.session_state:
        st.info("Complete a machine assessment to view its details.")
    else:
        result = st.session_state.latest_result

        st.write("**Classification Result**")
        st.write(result["Prediction"])

        st.write("**Estimated Failure Probability**")
        st.write(f'{result["Failure Probability (%)"]:.2f}%')

        st.write("**Operating Conditions Submitted**")

        details = {
            "Machine Type": result["Machine Type"],
            "Air Temperature": f'{result["Air Temperature (K)"]} K',
            "Process Temperature": f'{result["Process Temperature (K)"]} K',
            "Rotational Speed": f'{result["Rotational Speed (rpm)"]} rpm',
            "Torque": f'{result["Torque (Nm)"]} Nm',
            "Tool Wear": f'{result["Tool Wear (min)"]} min'
        }

        st.table(pd.DataFrame(details.items(), columns=["Feature", "Entered Value"]))

        st.caption("The classification is generated from the combined input features. It does not identify a confirmed cause of failure or prescribe maintenance actions.")

with tab3:
    st.subheader("Assessment History")

    if not st.session_state.history:
        st.info("No assessments have been recorded yet.")
    else:
        history_df = pd.DataFrame(st.session_state.history)
        st.dataframe(history_df, use_container_width=True, hide_index=True)

        if st.button("Clear Assessment History"):
            st.session_state.history = []
            if "latest_result" in st.session_state:
                del st.session_state.latest_result
            st.rerun()

st.divider()

st.markdown("""
<p style="font-size:12px;color:#64748B;margin-top:18px;">
⚠️ Predictions are estimates, not safety certifications. Always follow
established safety procedures and consult qualified personnel.
</p>
""", unsafe_allow_html=True)
