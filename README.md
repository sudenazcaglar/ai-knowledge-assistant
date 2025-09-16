# AI Knowledge Assistant

Small demo app to show the difference between a **raw LLM call** and a **LangChain RAG pipeline**.

## What it does

- Upload PDF/TXT/CSV files
- Ask questions about them
- See two answers side by side:
  1. Raw LLM (no context)
  2. LangChain RAG (with document context)

## Tech stack

- Python 3.10+
- [Streamlit](https://streamlit.io/) for the UI
- [LangChain](https://www.langchain.com/) for RAG
- [Chroma](https://www.trychroma.com/) as vector store
- [HuggingFace sentence-transformers](https://huggingface.co/sentence-transformers) for embeddings
- OpenAI (chat model)

## Run locally

```bash
git clone <repo-url>
cd ai-knowledge-assistant
python -m venv .venv
source .venv/bin/activate   # Windows: .venv\Scripts\activate
pip install -r requirements.txt
cp .env.example .env        # add your API key
streamlit run app.py
```

## Run locally

Open the new .env file and put your own key:
OPENAI_API_KEY=sk-your-key-here

## Start the app

streamlit run app.py

## Notes

- Embeddings use HuggingFace (no credits needed).
- Chat answers use OpenAI. You need your own API key.
- All processing is in-memory. Restarting clears the index.
