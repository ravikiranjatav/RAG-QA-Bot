# RAG QA Bot using LangChain and IBM Granite

A Retrieval-Augmented Generation (RAG) chatbot that answers questions from uploaded PDF documents using LangChain, ChromaDB, IBM Granite LLM, and Gradio.

---

## Features

- Upload PDF documents
- Extract and split document text
- Store embeddings in Chroma vector database
- Perform semantic retrieval
- Generate answers using IBM Granite LLM
- Interactive Gradio web interface

---

## Tech Stack

- Python
- LangChain
- IBM Watsonx Granite
- ChromaDB
- Gradio
- PyPDFLoader

---

## Architecture

```text
PDF
↓
Document Loader
↓
Text Splitter
↓
Embeddings
↓
Chroma Vector DB
↓
Retriever
↓
IBM Granite LLM
↓
Answer Generation
```

---

## Installation

```bash
pip install -r requirements.txt
```

---

## Run the Application

```bash
python qabot.py
```

---

## Screenshot

![QA Bot](screenshots/QA_bot.png)

---

## Learning Outcomes

- Retrieval-Augmented Generation (RAG)
- Vector Databases
- Semantic Search
- LangChain Pipelines
- LLM Integration
- Prompt Orchestration

---

## Author

Ravi Jatav  
IIT Guwahati | AI & Data Science Enthusiast

