import streamlit as st
import pandas as pd
import matplotlib.pyplot as plt
from textwrap import dedent

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="Student Performance Predictor",
    page_icon="🎓",
    layout="wide",
    initial_sidebar_state="expanded"
)


# --------------------------------------------------
# CUSTOM DESIGN
# --------------------------------------------------

st.markdown("""
<style>
.stApp {
    background: #F5F3FF;
    color: #172653;
}

[data-testid="stSidebar"] {
    background: #172653;
    min-width: 230px;
}

[data-testid="stSidebar"] * {
    color: white !important;
}

[data-testid="stSidebar"] hr {
    border-color: #6573A0;
}

.main-title {
    font-size: 38px;
    font-weight: 800;
    color: #192957;
    margin-bottom: 5px;
}

.gradient-title {
    color: #5834DC;
}

.hero-card {
    background: linear-gradient(120deg, #FFFFFF, #EAE6FF);
    padding: 28px;
    border-radius: 18px;
    border: 1px solid #DDD6FE;
    min-height: 245px;
    margin-bottom: 18px;
}

.custom-card {
    background: #FFFFFF;
    padding: 24px;
    border-radius: 17px;
    border: 1px solid #E4E1F5;
    box-shadow: 0 4px 15px rgba(40,30,100,0.06);
    margin-bottom: 18px;
}

.feature-card {
    background: #FFFFFF;
    padding: 20px;
    border-radius: 14px;
    border: 1px solid #E2DDF7;
    min-height: 145px;
    box-shadow: 0 3px 10px rgba(30,30,80,0.05);
}

div.stButton > button,
div.stFormSubmitButton > button {
    background: linear-gradient(90deg, #4B25D5, #7045EF);
    color: white !important;
    border: none;
    border-radius: 10px;
    padding: 12px 22px;
    font-weight: 700;
    width: 100%;
}

div.stButton > button:hover,
div.stFormSubmitButton > button:hover {
    background: #3518A5;
    color: white !important;
    border: none;
}

div[data-baseweb="input"] input {
    background: #FFFFFF;
    border: 1px solid #D9D6EC;
    border-radius: 8px;
    color: #172653;
}

[data-testid="stMetric"] {
    background: white;
    padding: 18px;
    border-radius: 13px;
    border: 1px solid #E4E1F5;
}

h2, h3 {
    color: #192957 !important;
}

footer {
    visibility: hidden;
}
</style>
""", unsafe_allow_html=True)


def render_html(content, *, sidebar=False):
    """Render an HTML fragment without Markdown treating it as a code block."""
    target = st.sidebar if sidebar else st
    target.markdown(dedent(content).strip(), unsafe_allow_html=True)


# --------------------------------------------------
# LOAD DATASET AND TRAIN MODEL
# --------------------------------------------------

try:
    data = pd.read_csv("dataset.csv")
except FileNotFoundError:
    st.error("dataset.csv was not found. Keep dataset.csv in the same folder as app.py.")
    st.stop()

data.columns = data.columns.str.strip()
data = data.dropna()

features = [
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments"
]
required_columns = features + ["Performance"]

missing_columns = [column for column in required_columns if column not in data.columns]
if missing_columns:
    st.error(
        "Dataset columns are missing: " + ", ".join(missing_columns)
        + ". Please check the column names in dataset.csv."
    )
    st.stop()

X = data[features]
y = data["Performance"]

if data.empty or y.nunique() < 2:
    st.error("The dataset must contain records from at least two performance categories.")
    st.stop()

if y.value_counts().min() < 2:
    st.error("Each performance category must have at least 2 records for stratified training.")
    st.stop()

if int(len(data) * 0.25) < y.nunique():
    st.error("There are not enough records for the test split. Add more dataset records.")
    st.stop()

X_train, X_test, y_train, y_test = train_test_split(
    X,
    y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

y_pred = model.predict(X_test)
accuracy = accuracy_score(y_test, y_pred)


# --------------------------------------------------
# SESSION STATE AND NAVIGATION
# --------------------------------------------------

if "result" not in st.session_state:
    st.session_state.result = None

if "details" not in st.session_state:
    st.session_state.details = None


def go_to_details():
    st.session_state.page = "Student Details"


# --------------------------------------------------
# SIDEBAR
# --------------------------------------------------

render_html("""
<div style="text-align:center; padding:15px 0 10px 0;">
    <div style="font-size:45px;">🎓</div>
    <h2 style="color:white !important; font-size:22px;">
        Student Performance Predictor
    </h2>
    <p style="color:#C7D2FE !important;">Machine Learning System</p>
</div>
""", sidebar=True)

st.sidebar.markdown("---")
st.sidebar.markdown(
    "<p style='font-weight:bold; font-size:13px;'>MAIN MENU</p>",
    unsafe_allow_html=True
)

page = st.sidebar.radio(
    "Navigation",
    [
        "Home",
        "Student Details",
        "Prediction Result",
        "Performance Analysis",
        "About Project"
    ],
    key="page",
    label_visibility="collapsed"
)


# ==================================================
# PAGE 1: HOME
# ==================================================

if page == "Home":

    st.markdown("""
    <div class="main-title">
        Student Performance <span class="gradient-title">Predictor</span>
    </div>
    <p style="font-size:18px; color:#555B78;">
        Machine Learning Based Prediction System
    </p>
    """, unsafe_allow_html=True)

    left, right = st.columns([1.35, 1])

    with left:
        render_html("""
        <div class="hero-card">
            <h1 style="color:#192957; font-size:42px;">Welcome! 👋</h1>
            <h3 style="color:#5834DC;">
                Predict Student Academic Performance
            </h3>
            <p style="font-size:17px; line-height:1.8; color:#343957;">
                Enter student details and find out whether the student
                will achieve High, Medium or Low performance using
                Machine Learning.
            </p>
        </div>
        """)

        st.button("Get Started →", on_click=go_to_details)

    with right:
        render_html("""
        <div class="hero-card" style="text-align:center;">
            <div style="font-size:105px; padding-top:10px;">🎓</div>
            <h2 style="color:#5834DC;">Smart Student Prediction</h2>
            <p style="font-size:17px; color:#555B78;">
                Learn • Analyze • Predict
            </p>
            <div style="font-size:35px; padding-top:12px;">📚 🏆 📈</div>
        </div>
        """)

    st.markdown("### Project Overview")

    col1, col2, col3 = st.columns(3)
    col1.metric("Total Students", len(data))
    col2.metric("Model Accuracy", f"{accuracy * 100:.2f}%")
    col3.metric("ML Algorithm", "Decision Tree")

    st.markdown("### Project Features")

    col1, col2, col3 = st.columns(3)

    with col1:
        render_html("""
        <div class="feature-card">
            <h2>📚</h2>
            <h3>Student Information</h3>
            <p>Enter student academic details.</p>
        </div>
        """)

    with col2:
        render_html("""
        <div class="feature-card">
            <h2>🤖</h2>
            <h3>ML Prediction</h3>
            <p>Predict student performance.</p>
        </div>
        """)

    with col3:
        render_html("""
        <div class="feature-card">
            <h2>📊</h2>
            <h3>Performance Analysis</h3>
            <p>Visualize student results.</p>
        </div>
        """)


# ==================================================
# PAGE 2: STUDENT DETAILS
# ==================================================

elif page == "Student Details":

    st.markdown(
        '<div class="main-title">👤 Enter Student Details</div>',
        unsafe_allow_html=True
    )
    st.write("Fill in the following information to predict performance.")

    with st.form("student_form"):

        col1, col2 = st.columns(2)

        with col1:
            st.markdown("### ⏰ Study Information")
            hours = st.number_input(
                "Study Hours",
                min_value=0.0,
                max_value=24.0,
                value=6.0,
                step=0.5
            )
            attendance = st.number_input(
                "Attendance (%)",
                min_value=0.0,
                max_value=100.0,
                value=85.0
            )

        with col2:
            st.markdown("### ⭐ Academic Information")
            marks = st.number_input(
                "Previous Marks",
                min_value=0.0,
                max_value=100.0,
                value=75.0
            )
            assignments = st.number_input(
                "Completed Assignments",
                min_value=0,
                max_value=10,
                value=5
            )

        submit = st.form_submit_button(
            "✨ Predict Performance",
            use_container_width=True
        )

    if submit:
        student = pd.DataFrame([{
            "Study_Hours": hours,
            "Attendance": attendance,
            "Previous_Marks": marks,
            "Assignments": assignments
        }])

        prediction = model.predict(student)[0]
        st.session_state.result = prediction
        st.session_state.details = student

        st.success("Prediction completed successfully!")
        st.info("Open Prediction Result from the sidebar to view the result.")


# ==================================================
# PAGE 3: PREDICTION RESULT
# ==================================================

elif page == "Prediction Result":

    st.markdown(
        '<div class="main-title">📋 Prediction Result</div>',
        unsafe_allow_html=True
    )

    if st.session_state.result is not None:

        result = str(st.session_state.result)
        result_key = result.strip().lower()

        if result_key == "high":
            render_html("""
            <div style="background:#DDF8E8; border:1px solid #A5E6BF;
                        border-radius:18px; padding:35px; text-align:center;">
                <div style="font-size:55px;">✅</div>
                <h1 style="color:#16834A;">HIGH PERFORMANCE</h1>
                <h3 style="color:#166534;">Excellent! Keep up the great work.</h3>
                <p>Predicted Student Result</p>
            </div>
            """)

        elif result_key == "medium":
            render_html("""
            <div style="background:#FFF4D9; border:1px solid #F5D58A;
                        border-radius:18px; padding:35px; text-align:center;">
                <div style="font-size:55px;">⭐</div>
                <h1 style="color:#B77900;">MEDIUM PERFORMANCE</h1>
                <h3 style="color:#926000;">Good! Keep improving your performance.</h3>
                <p>Predicted Student Result</p>
            </div>
            """)

        else:
            render_html("""
            <div style="background:#FFE5E5; border:1px solid #F5B5B5;
                        border-radius:18px; padding:35px; text-align:center;">
                <div style="font-size:55px;">⚠️</div>
                <h1 style="color:#C62828;">LOW PERFORMANCE</h1>
                <h3 style="color:#991B1B;">Needs Improvement! Work harder.</h3>
                <p>Predicted Student Result</p>
            </div>
            """)

        st.markdown("### 📚 Entered Student Details")

        display_details = st.session_state.details.rename(columns={
            "Study_Hours": "Study Hours",
            "Attendance": "Attendance (%)",
            "Previous_Marks": "Previous Marks",
            "Assignments": "Completed Assignments"
        })

        st.dataframe(
            display_details,
            use_container_width=True,
            hide_index=True
        )

    else:
        st.warning("Please enter student details first to see the prediction.")


# ==================================================
# PAGE 4: PERFORMANCE ANALYSIS
# ==================================================

elif page == "Performance Analysis":

    st.markdown(
        '<div class="main-title">📊 Performance Analysis</div>',
        unsafe_allow_html=True
    )
    st.write("Insights and graphical analysis of student performance.")

    st.metric("Model Accuracy", f"{accuracy * 100:.2f}%")

    chart_col1, chart_col2 = st.columns(2)

    with chart_col1:
        st.markdown("### Student Performance Distribution")
        result_count = data["Performance"].value_counts()

        fig, ax = plt.subplots(figsize=(6, 4))
        result_count.plot(kind="bar", ax=ax, color="#6545DB")
        ax.set_xlabel("Performance Category")
        ax.set_ylabel("Number of Students")
        ax.set_title("Student Performance Distribution")
        ax.grid(axis="y", alpha=0.2)
        fig.tight_layout()
        st.pyplot(fig)
        plt.close(fig)

    with chart_col2:
        st.markdown("### Performance Share")
        fig2, ax2 = plt.subplots(figsize=(6, 4))
        result_count.plot(
            kind="pie",
            ax=ax2,
            autopct="%1.1f%%",
            startangle=90,
            ylabel=""
        )
        ax2.set_title("Result Distribution")
        fig2.tight_layout()
        st.pyplot(fig2)
        plt.close(fig2)

    st.markdown("### 🎯 Confusion Matrix")

    labels = sorted(y.unique().tolist())
    cm = confusion_matrix(y_test, y_pred, labels=labels)

    fig3, ax3 = plt.subplots(figsize=(7, 4))
    image = ax3.imshow(cm, cmap="Purples")
    ax3.set_xticks(range(len(labels)))
    ax3.set_yticks(range(len(labels)))
    ax3.set_xticklabels(labels)
    ax3.set_yticklabels(labels)
    ax3.set_xlabel("Predicted Performance")
    ax3.set_ylabel("Actual Performance")
    ax3.set_title("Confusion Matrix")

    for i in range(len(labels)):
        for j in range(len(labels)):
            ax3.text(j, i, cm[i, j], ha="center", va="center", fontsize=13)

    fig3.colorbar(image, ax=ax3)
    fig3.tight_layout()
    st.pyplot(fig3)
    plt.close(fig3)

    st.markdown("### 📑 Classification Report")
    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )
    st.dataframe(
        pd.DataFrame(report).transpose(),
        use_container_width=True
    )

    st.markdown("### 📚 Dataset Information")
    st.write("Total Records:", len(data))
    st.dataframe(data, use_container_width=True)


# ==================================================
# PAGE 5: ABOUT PROJECT
# ==================================================

elif page == "About Project":

    st.markdown(
        '<div class="main-title">ℹ️ About This Project</div>',
        unsafe_allow_html=True
    )

    render_html("""
    <div class="custom-card">
        <h2>🎓 Student Performance Prediction</h2>
        <p style="font-size:17px; line-height:1.8;">
            This project is a Machine Learning based web application
            developed to predict student academic performance using
            study hours, attendance, previous marks and completed assignments.
        </p>
    </div>
    """)

    st.markdown("### ⚙️ Technologies Used")

    tech1, tech2, tech3 = st.columns(3)

    with tech1:
        st.info("🐍 Python")
        st.info("🐼 Pandas")
        st.info("🔢 NumPy")

    with tech2:
        st.info("🤖 Scikit-learn")
        st.info("📊 Matplotlib")
        st.info("📈 Streamlit")

    with tech3:
        st.info("🌐 Web Application")
        st.info("🌳 Decision Tree")
        st.info("📉 Data Analysis")

    st.markdown("### 🤖 Machine Learning Algorithm")

    render_html("""
    <div class="feature-card">
        <h3>🌳 Decision Tree Classifier</h3>
        <p>
            Decision Tree Classifier is used to analyze student academic
            information and predict performance categories.
        </p>
    </div>
    """)

    st.markdown("### 🎯 Project Objectives")
    st.success("✔ Predict student academic performance")
    st.success("✔ Analyze student academic data")
    st.success("✔ Visualize performance using graphs")
    st.success("✔ Help identify students who need improvement")

    st.markdown("### 🏆 Prediction Categories")
    col1, col2, col3 = st.columns(3)
    col1.success("🟢 High Performance")
    col2.warning("🟡 Medium Performance")
    col3.error("🔴 Low Performance")

    st.markdown("---")
    st.markdown(
        "<p style='text-align:center;color:#777;'>"
        "Student Performance Predictor | Machine Learning Project"
        "</p>",
        unsafe_allow_html=True
    )
