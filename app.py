import streamlit as st

st.title("AI Meeting Assistant")

st.write("Welcome to the Meeting Assistant Agent!")

audio = st.file_uploader(
    "Upload your meeting audio",
    type=["mp3", "wav", "m4a"]
)

if audio:
    st.success("Audio uploaded successfully!")