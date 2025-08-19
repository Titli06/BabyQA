
-----

````markdown
# BabyQA 👶 - Multilingual Document QA Assistant

BabyQA is a Retrieval-Augmented Generation (RAG) application that allows users to upload PDF documents and ask questions about their content. It supports both text and voice input and runs entirely on a local machine using open-source models, ensuring complete privacy.

## Features

-   **PDF Question-Answering:** Upload one or more PDFs and ask complex questions about the content.
-   **Multilingual Support:** Uses multilingual embedding models to understand questions and documents in various languages.
-   **Voice Input:** Supports voice-to-text transcription for hands-free questioning using a local Whisper model.
-   **100% Local & Private:** Runs entirely on your local machine using Ollama. No data ever leaves your computer.
-   **No API Keys Required:** Completely free to run with no external API costs.

## Tech Stack

-   **Framework:** Streamlit
-   **LLM:** Ollama (`gemma:2b`)
-   **Embeddings:** `sentence-transformers`
-   **Vector Store:** ChromaDB
-   **Speech-to-Text:** Whisper (via `SpeechRecognition`)
-   **Core Libraries:** LangChain, PyPDF2

## Setup and Installation

**1. Prerequisites:**
-   Python 3.9+
-   [Ollama](https://ollama.com/) installed and running.

**2. Clone the repository:**
Replace `YOUR_USERNAME` and `YOUR_REPOSITORY_NAME` with your actual GitHub details.
```bash
git clone [https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git](https://github.com/YOUR_USERNAME/YOUR_REPOSITORY_NAME.git)
cd YOUR_REPOSITORY_NAME
````

**3. Set up the environment:**

```bash
# Create and activate a virtual environment
python -m venv venv
# On Windows
venv\Scripts\activate
# On macOS/Linux
source venv/bin/activate

# Install dependencies
pip install -r requirements.txt
```

**4. Download the LLM:**
This command downloads the `gemma:2b` model for Ollama to use.

```bash
ollama pull gemma:2b
```

## How to Run

Once the setup is complete, run the Streamlit application from your terminal:

```bash
streamlit run app.py
```

Open your browser to the local URL provided by Streamlit to start using the application. The first time you run it, the embedding and speech-to-text models will be downloaded, which may take a few minutes.

```
```