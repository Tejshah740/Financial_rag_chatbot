# NVIDIA Financial Statement RAG Chatbot

An end-to-end, local Retrieval-Augmented Generation (RAG) assistant designed to parse and answer complex financial questions from mock NVIDIA financial statements. It combines a robust, async-enabled **FastAPI** backend with a responsive, glassmorphic **NVIDIA-themed Web UI** styled in a glowing slate/emerald green dark mode.

---

## 🚀 Key Features

* **Instant Startup & Async Loading**: Rather than hanging the server on boot while downloading/loading the 3GB LLM model, the pipeline loads in a background thread, enabling instant server startup.
* **Health & Status API**: Includes a `/status` endpoint which the frontend polls to display model loading progress and hardware initialization warnings.
* **Modern Web Interface**: Serving a single-page app (SPA) with a custom, glowing dashboard, preset financial questions, typing animations, and markdown rendering.
* **Source Document Citation Inspector**: Under every bot answer, users can expand an accordion to see the exact text chunks retrieved by FAISS along with PDF page number metadata.
* **Robust Text Extraction**: Fixed a critical extraction bug to index and parse all document pages rather than only the final page.
* **Persistent Cache Containerization**: Built-in `docker-compose.yml` mounts a local cache volume to prevent model downloads from repeating across container restarts.

---

## 🏗️ Architecture

```mermaid
graph TD
    UI[Frontend Web Dashboard /] -->|POST /query| API[FastAPI Server]
    UI -->|GET /status| API
    
    subgraph Backend Pipeline
        API -->|Check Readiness / Query| RAG[RAG System Manager]
        PDF[(data/NVIDIA_Statements.pdf)] -->|pdfplumber| Loader[Document Loader]
        Loader -->|Page-by-page Docs with Metadata| Splitter[RecursiveCharacterTextSplitter]
        Splitter -->|Chunks| FAISS[(FAISS Vector Store)]
        
        RAG -->|1. Retrieve Context MMR| FAISS
        RAG -->|2. Feed Prompt & Chunks| LLM[Qwen-2.5-1.5B-Instruct LLM]
        LLM -->|3. Generate Answer| RAG
    end
```

---

## 🛠️ Tech Stack

* **Backend**: FastAPI, Python 3.11, Uvicorn
* **RAG Framework**: LangChain, LangChain-Community, LangChain-HuggingFace
* **Vector DB**: FAISS (Facebook AI Similarity Search)
* **Embeddings**: `sentence-transformers/all-MiniLM-L6-v2` (384-dimensional)
* **Generative Model**: `Qwen/Qwen2.5-1.5B-Instruct` (Local transformer pipeline running locally)
* **Frontend**: HTML5, Vanilla CSS3 (Custom Variables, Frosted glass filter, Keyframes), JavaScript (ES6+), Marked.js (Markdown parsing)

---

## 📦 Getting Started

### Option A: Running with Docker Compose (Recommended)

Make sure you have Docker installed.

1. **Start the Chatbot**:
   ```bash
   docker compose up -d
   ```
2. **Access the Interface**:
   Open [http://localhost:8000](http://localhost:8000) in your web browser.
3. **Monitor Model Download Status**:
   The frontend will show a warning: `Initializing AI...`. You can watch the backend pull the model weights in your terminal:
   ```bash
   docker compose logs -f
   ```

---

### Option B: Local Python Installation

1. **Clone the Repository**:
   ```bash
   git clone https://github.com/Tejshah740/Financial_rag_chatbot.git
   cd Financial_rag_chatbot
   ```
2. **Create a Virtual Environment**:
   ```bash
   python3 -m venv venv
   source venv/bin/activate
   ```
3. **Install Dependencies**:
   ```bash
   pip install -r requirements.txt
   ```
4. **Start the Server**:
   ```bash
   uvicorn app:app --reload
   ```
5. **Open Browser**:
   Navigate to [http://localhost:8000](http://localhost:8000).

---

## 📊 Sample Financial PDF Structure

The practice PDF (`data/NVIDIA_Financial_Statements_RAG_Practice.pdf`) is pre-loaded and contains three primary sections:
* **Page 1**: Consolidated Balance Sheet (Cash & Cash Equivalents, Marketable Securities, Total Assets, Total Liabilities, Shareholders' Equity).
* **Page 2**: Consolidated Statement of Income (Revenue, Cost of Revenue, Gross Profit, R&D Expenses, Operating Income, Net Income).
* **Page 3**: Consolidated Statement of Cash Flows (Cash from Operating Activities, Capital Expenditures, Share Repurchases & Dividends, Net Change in Cash).

---

## 🔌 API Endpoints

### 1. Serve Dashboard
* **Endpoint**: `GET /`
* **Response**: Serves static dashboard HTML (`static/index.html`).

### 2. Check Pipeline Initialization Status
* **Endpoint**: `GET /status`
* **Response**:
  ```json
  {
    "status": "initializing", // "idle", "initializing", "ready", or "error"
    "initialized": false,
    "error": null
  }
  ```

### 3. Ask RAG Chatbot
* **Endpoint**: `POST /query`
* **Request Header**: `Content-Type: application/json`
* **Request Body**:
  ```json
  {
    "question": "What is the Gross Profit listed in the Statement of Income?"
  }
  ```
* **Response Body**:
  ```json
  {
    "answer": "According to the Consolidated Statement of Income, the Gross Profit is listed as XX,XXX million USD.",
    "sources": [
      {
        "id": 1,
        "page": 2,
        "content": "Consolidated Statement of Income (Sample Layout)... Gross Profit XX,XXX"
      }
    ]
  }
  ```

---

## 📂 Directory Layout

```
.
├── data/
│   ├── NVIDIA_Financial_Statements_RAG_Practice.pdf  # Target PDF
│   └── loader.py                                      # pdfplumber parsing script
├── static/
│   └── index.html                                     # Web Interface HTML/JS/CSS
├── .gitignore                                         # Git hygiene configurations
├── app.py                                             # FastAPI API & Routes
├── docker-compose.yml                                 # Docker Compose script
├── dockerfile                                         # App Docker image blueprint
├── rag.py                                             # RAG Manager class (FAISS & Qwen)
└── requirements.txt                                   # Python packaging dependencies
```
