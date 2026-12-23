
# 1. Import Libraries
import streamlit as st
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt
import seaborn as sns

from sklearn.model_selection import train_test_split
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score
from sklearn.metrics import classification_report
from sklearn.metrics import confusion_matrix

# 2. Load Dataset
data = pd.read_csv("dataset.csv")

# Remove extra spaces from column names
data.columns = data.columns.str.strip()

# 3. Check Missing Values
data = data.dropna()

# 4. Separate Input and Output
X = data[[
    "Study_Hours",
    "Attendance",
    "Previous_Marks",
    "Assignments"
]]

y = data["Performance"]

# 5. Split Dataset
X_train, X_test, y_train, y_test = train_test_split(
    X, y,
    test_size=0.25,
    random_state=42,
    stratify=y
)

# 6. Train Machine Learning Model
model = DecisionTreeClassifier(random_state=42)
model.fit(X_train, y_train)

# 7. Predict Test Data
y_pred = model.predict(X_test)

# 8. Calculate Accuracy
accuracy = accuracy_score(y_test, y_pred)


# 9. Website Configuration
st.set_page_config(
    page_title="Student Performance Prediction",
    page_icon="🎓",
    layout="wide"
)

# 10. Sidebar
st.sidebar.title("🎓 Student Predictor")

page = st.sidebar.radio(
    "Select Page",
    [
        "Home",
        "Student Details",
        "Prediction Result",
        "Performance Analysis",
        "About Project"
    ]
)


# PAGE 1: HOME
if page == "Home":

    st.title("Student Performance Prediction")

    st.subheader("Welcome to Student Prediction System")

    st.write(
        "This website predicts student performance "
        "using Machine Learning."
    )

    col1, col2, col3 = st.columns(3)

    col1.metric("Total Students", len(data))

    col2.metric("Model Accuracy",
                f"{accuracy * 100:.2f}%")

    col3.metric("ML Algorithm", "Decision Tree")

    st.info("Use Student Details page to predict performance.")


# PAGE 2: STUDENT DETAILS
elif page == "Student Details":

    st.title("Student Details")

    st.write("Enter Student Information")

    with st.form("student_form"):

        hours = st.number_input(
            "Study Hours",
            min_value=0.0,
            max_value=24.0,
            value=5.0
        )

        attendance = st.number_input(
            "Attendance (%)",
            min_value=0.0,
            max_value=100.0,
            value=75.0
        )

        marks = st.number_input(
            "Previous Marks",
            min_value=0.0,
            max_value=100.0,
            value=60.0
        )

        assignments = st.number_input(
            "Completed Assignments",
            min_value=0,
            max_value=10,
            value=5
        )

        submit = st.form_submit_button("Predict Performance")

    if submit:

        new_student = pd.DataFrame([{
            "Study_Hours": hours,
            "Attendance": attendance,
            "Previous_Marks": marks,
            "Assignments": assignments
        }])

        prediction = model.predict(new_student)

        st.session_state["result"] = prediction[0]
        st.session_state["details"] = new_student

        st.success("Prediction Completed Successfully!")


# PAGE 3: PREDICTION RESULT
elif page == "Prediction Result":

    st.title("Prediction Result")

    if "result" in st.session_state:

        result = st.session_state["result"]

        if result == "High":

            st.success("Excellent! High Performance")

        elif result == "Medium":

            st.warning("Good! Medium Performance")

        else:

            st.error("Needs Improvement! Low Performance")

        st.subheader("Student Details")

        st.dataframe(st.session_state["details"])

    else:

        st.info("Please enter student details first.")


# PAGE 4: PERFORMANCE ANALYSIS
elif page == "Performance Analysis":

    st.title("Performance Analysis")

    st.metric(
        "Model Accuracy",
        f"{accuracy * 100:.2f}%"
    )

    st.subheader("Student Performance Graph")

    result_count = data["Performance"].value_counts()

    fig, ax = plt.subplots()

    sns.barplot(
        x=result_count.index,
        y=result_count.values,
        ax=ax
    )

    ax.set_xlabel("Performance")
    ax.set_ylabel("Number of Students")
    ax.set_title("Student Performance Distribution")

    st.pyplot(fig)

    st.subheader("Confusion Matrix")

    cm = confusion_matrix(
        y_test,
        y_pred,
        labels=["Low", "Medium", "High"]
    )

    fig2, ax2 = plt.subplots()

    sns.heatmap(
        cm,
        annot=True,
        fmt="d",
        cmap="Blues",
        xticklabels=["Low", "Medium", "High"],
        yticklabels=["Low", "Medium", "High"],
        ax=ax2
    )

    ax2.set_xlabel("Predicted Performance")
    ax2.set_ylabel("Actual Performance")

    st.pyplot(fig2)

    st.subheader("Classification Report")

    report = classification_report(
        y_test,
        y_pred,
        output_dict=True,
        zero_division=0
    )

    st.dataframe(pd.DataFrame(report).transpose())


# PAGE 5: ABOUT PROJECT
elif page == "About Project":

    st.title("About Project")

    st.write(
        "Student Performance Prediction Using Machine Learning"
    )

    st.subheader("Project Objective")

    st.write(
        "To predict student performance based on "
        "study hours, attendance, previous marks "
        "and completed assignments."
    )

    st.subheader("Technologies Used")

    st.write("1. Python")
    st.write("2. Pandas")
    st.write("3. NumPy")
    st.write("4. Scikit-learn")
    st.write("5. Matplotlib")
    st.write("6. Seaborn")
    st.write("7. Streamlit")

    st.subheader("Machine Learning Algorithm")

    st.write("Decision Tree Classifier")

    st.subheader("Prediction Categories")

    st.success("High Performance")

    st.warning("Medium Performance")

    st.error("Low Performance")
