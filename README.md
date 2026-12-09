# DAVIET RAG Chatbot

An intelligent Retrieval-Augmented Generation (RAG) conversational assistant built for **DAV Institute of Engineering and Technology (DAVIET)**. This project ingests institutional documentation, chunks and embeds the data into a local vector store, and provides an interactive web interface backed by advanced LLMs via OpenRouter.

---

## 🏗️ Project Architecture & Directory Structure

```text
Daviet RAG project/
│
├── data/
│   └── raw/                   # Raw scraped text documents (.txt) with metadata
│
├── Ingestion/
│   ├── document_convertor.py  # Parses raw .txt files, extracts metadata, outputs JSON
│   ├── chunking_docs.py       # Splits documents into overlapping text chunks
│   └── processed_documents.json # Serialized processed documents
│
├── vectordb/
│   ├── embeddings_docs.py     # Generates embeddings and saves the FAISS index
│   └── faiss_index/           # Local FAISS vector database files
│
├── Generation/
│   ├── generation.py          # RAG retrieval logic, history management, and system prompt
│   └── app.py                 # Streamlit interactive web user interface
│
├── .env                       # Environment configuration (API keys)
└── README.md                  # Project documentation
```

---

## 🚀 Key Features

- **Document Ingestion & Metadata Extraction**: Automatically parses raw `.txt` files containing webpage content, extracts URLs, titles, and descriptions, and structures them into LangChain Document objects.
- **Smart Text Chunking**: Utilizes LangChain's `RecursiveCharacterTextSplitter` (chunk size: 800, overlap: 80) to preserve context continuity across chunks.
- **Vector Embeddings & FAISS Storage**: Employs OpenAI embeddings (`openai/text-embedding-3-small`) via OpenRouter to index document chunks into a high-performance local FAISS vector store.
- **Professional Context-Aware Generation**: Powered by `openai/gpt-4o-mini` through OpenRouter, featuring a professional system prompt tailored for DAVIET that handles missing information gracefully without blunt responses.
- **Interactive Streamlit Web UI**: A chat interface (`💬 DAViet RAG Chatbot`) supporting conversation history and collapsible source citations with metadata inspection.

---

## 📋 Prerequisites

- **Python**: `3.10` or higher
- **OpenRouter API Key**: Required for embeddings and chat generation.

---

## 🛠️ Installation & Setup

1. **Clone the Repository & Navigate to Project Root**:
   ```bash
   cd "Daviet RAG project"
   ```

2. **Configure Environment Variables**:
   Create a `.env` file in the project root and add your OpenRouter API key:
   ```env
   OPENROUTER_API_KEY=your_openrouter_api_key_here
   ```

3. **Install Dependencies**:
   Ensure required packages (such as `langchain`, `langchain-community`, `langchain-openai`, `faiss-cpu`, `streamlit`, `python-dotenv`) are installed in your Python environment.

---

## 🏃‍♂️ Usage Guide

### Step 1: Process Raw Documents
Convert raw `.txt` files from `data/raw/` into structured JSON:
```bash
python Ingestion/document_convertor.py
```

### Step 2: Build the FAISS Vector Store
Chunk the processed documents, generate embeddings, and build the local FAISS index:
```bash
python vectordb/embeddings_docs.py
```

### Step 3: Run the Streamlit Chatbot UI
Launch the interactive web application:
```bash
streamlit run Generation/app.py
```

---

## 📄 License & Attribution
Developed for DAV Institute of Engineering and Technology (DAVIET).
