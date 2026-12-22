
# AI Meeting Assistant

## Project Overview

AI Meeting Assistant is a Python-based application that
converts meeting audio recordings into text and generates
useful meeting information using AI.

## Features

- Upload meeting audio recordings.
- Convert audio into text using Faster-Whisper.
- Generate meeting summaries.
- Extract important action items.
- Generate meeting minutes.
- Download meeting minutes as a Word document.

## Technologies Used

- Python
- Streamlit
- Faster-Whisper
- Ollama (llama3.2)
- python-docx

## Project Structure

    app.py                      Streamlit interface
    src/meeting_assistant/
        transcription.py        Speech to text
        meeting_agent.py        Meeting analysis (Ollama)
        minutes_generator.py    Word document output
    requirements.txt            Direct dependencies
    requirements-lock.txt       Full pinned environment

## How to Run Locally

Requires Python 3.12 or newer and [Ollama](https://ollama.com).

1. Clone this repository and open its folder.
2. Install the required packages:

       pip install -r requirements.txt

3. Download the language model (Ollama must be running):

       ollama pull llama3.2

4. Run the application:

       streamlit run app.py

5. Open the local URL displayed in the terminal.

## Project Purpose

The objective of this application is to reduce
manual meeting documentation and help users
quickly identify discussions, decisions and tasks.
