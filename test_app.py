import streamlit as st

st.set_page_config(
    page_title="Testing Streamlit",
    layout="wide"
)

st.title("Welcome to Streamlit")

st.success("Application is running!")

st.write("Testing Streamlit using VS Code.")

st.header("Student Information")

name = st.text_input("Enter your name")

if name:
    st.write(f"Hello, {name}!")

age = st.number_input(
    "Enter your age",
    min_value=1,
    max_value=100
)

st.write("Your age:", age)

st.button("Submit")
