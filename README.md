# 📚 Local PDF Study Bot (RAG)

A fully local, private AI study assistant that reads university notes (PDFs) and answers questions using your own files as context.

Powered by **Ollama** (local LLM), **ChromaDB** (vector database), **LangChain** (orchestration), and **Streamlit** (UI).

Everything is run locally and requires no internet connection.

## ⚙️ Prerequisites

Before installing the Python packages, you must have **Ollama** installed on your computer to run the local AI models.

1. Download and install [Ollama](https://ollama.com/).
2. Open your terminal or command prompt and download the two required models:

   **Download the text generation model (LLM):**

   ```bash
   ollama run llama3
   ```

3. Download the embedding model (For vectorising PDFs)

```
ollama pull nomic-embed-text
```

## 🚀 Installation

1. Clone repo to local machine
2. Open a terminal in the project folder
3. Create a venv

```# On macOS/Linux:
python -m venv venv
source venv/bin/activate

# On Windows:
python -m venv venv
venv\Scripts\activate
```

4. Install required python dependencies

```pip install streamlit langchain langchain-community langchain-chroma langchain-ollama pypdf

```

## ▶️ Running the App

1. Run main.py using streamit

```streamlit run app.py

```
