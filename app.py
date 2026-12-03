
import streamlit as st
import pandas as pd
import joblib
import plotly.express as px

# ---------------------------------
# 1. Page Configuration
# ---------------------------------

st.set_page_config(
    page_title="Student Risk Prediction",
    page_icon="🎓",
    layout="wide"
)

st.title("🎓 Student Performance & Dropout Risk Dashboard")
st.write("Student Analytics and Machine Learning Prediction System")

# ---------------------------------
# 2. Load Dataset
# ---------------------------------

@st.cache_data
def load_data():
    return pd.read_csv("final_student_dataset.csv")

df = load_data()

# ---------------------------------
# 3. Load ML Model
# ---------------------------------

@st.cache_resource
def load_model():
    return joblib.load("Log_Model.pkl")

try:
    model = load_model()
    model_error = None
except Exception as e:
    model = None
    model_error = str(e)

# ---------------------------------
# 4. Sidebar Filters
# ---------------------------------

st.sidebar.header("Student Filters")

risk_options = ["All"] + sorted(
    df["needs_help_band"].dropna().unique().tolist()
)

selected_risk = st.sidebar.selectbox(
    "Select Risk Category",
    risk_options
)

# ---------------------------------
# 5. Dashboard Metrics
# ---------------------------------

total_students = len(df)

risk_counts = df["needs_help_band"].value_counts()

red_students = risk_counts.get("Red", 0)
yellow_students = risk_counts.get("Yellow", 0)
green_students = risk_counts.get("Green", 0)

col1, col2, col3, col4 = st.columns(4)

col1.metric("Total Students", f"{total_students:,}")
col2.metric("Red Risk", f"{red_students:,}")
col3.metric("Yellow Risk", f"{yellow_students:,}")
col4.metric("Green Risk", f"{green_students:,}")

st.divider()

# ---------------------------------
# 6. Risk Category Chart
# ---------------------------------

st.subheader("📊 Student Risk Distribution")

risk_chart = (
    df["needs_help_band"]
    .value_counts()
    .rename_axis("Risk Category")
    .reset_index(name="Students")
)

fig = px.pie(
    risk_chart,
    names="Risk Category",
    values="Students",
    title="Students by Risk Category",
    hole=0.4
)

st.plotly_chart(fig, use_container_width=True)

# ---------------------------------
# 7. Attendance Analysis
# ---------------------------------

st.subheader("📈 Attendance Analysis")

attendance_chart = px.histogram(
    df,
    x="attendance_rate",
    color="needs_help_band",
    title="Attendance Rate by Risk Category",
    nbins=30
)

st.plotly_chart(
    attendance_chart,
    use_container_width=True
)

# ---------------------------------
# 8. Filtered Student Dataset
# ---------------------------------

st.subheader("📋 Student Records")

filtered_df = df.copy()

if selected_risk != "All":
    filtered_df = filtered_df[
        filtered_df["needs_help_band"] == selected_risk
    ]

st.write(f"Number of matching students: {len(filtered_df):,}")

st.dataframe(
    filtered_df.head(1000),
    use_container_width=True
)

# ---------------------------------
# 9. Search Student
# ---------------------------------

st.divider()
st.subheader("🔍 Search Student")

student_id = st.text_input(
    "Enter Student ID",
    placeholder="Example: dr2026_1"
)

if student_id:

    student = df[
        df["student_id"].astype(str) == student_id.strip()
    ]

    if not student.empty:

        st.success("Student Found!")

        st.dataframe(
            student,
            use_container_width=True
        )

        student_row = student.iloc[0]

        st.write("### Student Details")

        c1, c2, c3 = st.columns(3)

        c1.metric(
            "Attendance",
            f"{student_row['attendance_rate']:.2f}"
        )

        c2.metric(
            "GPA Average",
            f"{student_row['gpa_score_avg']:.2f}"
        )

        c3.metric(
            "Needs Help Score",
            f"{student_row['needs_help_score']:.4f}"
        )

        st.write(
            "**Existing Risk Category:**",
            student_row["needs_help_band"]
        )

        # ---------------------------------
        # 10. ML Model Prediction
        # ---------------------------------

        st.write("### 🤖 Machine Learning Prediction")

        if model is not None:

            try:
                # Get the exact input columns expected
                # by the trained pipeline.
                expected_features = list(model.feature_names_in_)

                input_data = student[expected_features]

                prediction = model.predict(input_data)[0]

                st.info(
                    f"Predicted Student Support Category: {prediction}"
                )

                if hasattr(model, "predict_proba"):

                    probabilities = model.predict_proba(input_data)[0]

                    probability_df = pd.DataFrame({
                        "Category": model.classes_,
                        "Probability": probabilities
                    })

                    st.write("Prediction Probabilities")

                    st.dataframe(
                        probability_df,
                        use_container_width=True
                    )

            except Exception as e:
                st.error(f"Prediction error: {e}")

        else:
            st.error("Model could not be loaded.")

    else:
        st.warning("Student ID not found. Please check the ID.")

# ---------------------------------
# 11. Footer
# ---------------------------------

st.divider()

st.caption(
    "Student Performance & Dropout Risk Prediction "
    "| Built using Python, Streamlit and Machine Learning"
)
