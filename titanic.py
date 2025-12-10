import streamlit as st
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt

st.title("Titanic Dataset EDA")

@st.cache_data
def load_data():
    return sns.load_dataset("titanic")

df = load_data()


option = st.radio(
    "Select your option",
    [":blue[EDA]", "About this dataset"],
    captions=[
        "Explore Titanic dataset",
        "Dataset history"
    ]
)

if option == ":blue[EDA]":

    sub_option = st.radio(
        "Select analysis topic",
        ["Describe Size & Shape", "Data Types", "Missing Values",
         "Describe Statistics", "Visualizations", "Insights", "Summary"]
    )

    # ---- Size & Shape ----
    if sub_option == "Describe Size & Shape":
        st.subheader("Dataset Size & Shape")
        st.write(f"**Rows:** {df.shape[0]}")
        st.write(f"**Columns:** {df.shape[1]}")
        st.write("### First 5 Rows")
        st.write(df.head())

    # ---- Data Types ----
    elif sub_option == "Data Types":
        st.subheader("Column Data Types")
        st.write(df.dtypes)

    # ---- Missing Values ----
    elif sub_option == "Missing Values":
        st.subheader("Missing Values in Dataset")
        st.write(df.isna().sum())

        # Missing value bar chart
        fig, ax = plt.subplots()
        df.isna().sum().plot(kind="bar", ax=ax)
        ax.set_title("Missing Values per Column")
        st.pyplot(fig)

    # ---- Describe Statistics ----
    elif sub_option == "Describe Statistics":
        st.subheader("Statistical Summary")
        st.write(df.describe(include='all'))

    # ---- Visualizations ----
    elif sub_option == "Visualizations":
        st.subheader("Survival Count")

        fig, ax = plt.subplots()
        sns.countplot(data=df, x="survived", ax=ax)
        st.pyplot(fig)

        st.subheader("Survival by Gender")
        fig, ax = plt.subplots()
        sns.countplot(data=df, x="sex", hue="survived", ax=ax)
        st.pyplot(fig)

        st.subheader("Age Distribution")
        fig, ax = plt.subplots()
        df["age"].hist(bins=30, ax=ax)
        st.pyplot(fig)

    # ---- Insights ----
    elif sub_option == "Insights":
        st.subheader("Insights from Titanic Dataset")
        st.write("""
        • Females had a **much higher survival rate** compared to males.  
        • First-class passengers had the best chances of survival.  
        • Many age values are missing, meaning analysis may require imputation.  
        • Most passengers were adults — children formed a small portion.  
        • Fare varies widely, indicating economic diversity among passengers.  
        """)

    # ---- Summary ----
    elif sub_option == "Summary":
        st.subheader("Final Summary")
        st.write("""
        The Titanic dataset provides detailed passenger information including 
        age, sex, class, fare, and survival. It is ideal for performing 
        classification, survival prediction, and demographic analysis.  
        
        The data reveals strong relationships among gender, passenger class, 
        and survival chances, making it one of the most popular datasets for 
        machine learning beginners.
        """)


else:
    st.title("About the Titanic Dataset")
    st.write("""
    The Titanic dataset contains information about passengers aboard the RMS Titanic, which 
    sank in 1912. The dataset is widely used for machine learning and statistical analysis.
    
    It includes passenger details such as:
    - Age  
    - Gender  
    - Class (1st, 2nd, 3rd)  
    - Fare  
    - Survival status  
    """)

    # Visualization
    fig, ax = plt.subplots()
    ax.hist(df["age"].dropna(), bins=20)
    ax.set_title("Age Distribution of Titanic Passengers")
    st.pyplot(fig)