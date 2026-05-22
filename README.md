# Chatbot Backend with RAG

A Python-based backend for an intelligent chatbot system that uses **Retrieval-Augmented Generation (RAG)** to answer questions based on PDF documents. The system leverages local language models via Ollama and vector embeddings for semantic search.

## 📋 Overview

This project implements a chatbot backend that:
- Processes PDF documents and extracts text using both structured parsing and OCR
- Creates vector embeddings for semantic search using FAISS
- Integrates with Ollama to run local LLMs (tested with Llama 3.1)
- Provides a REST API with streaming responses
- Maintains conversation history

## 🏗️ Project Structure

```
chatbot-backend/
├── app.py                 # Flask application and API endpoints
├── pdf_processor.py       # PDF extraction and text processing
├── vector_store.py        # Vector embeddings and FAISS index management
├── requirements.txt       # Python dependencies
├── data/
│   ├── pdfs/             # PDF documents to process
│   ├── pdf.index         # FAISS vector index
│   └── pdf_metadata.pkl  # Metadata for indexed documents
└── chat_history.json     # Chat conversation history
```

## 🚀 Getting Started

### Prerequisites

- Python 3.8+
- Ollama installed and running locally (default: `http://localhost:11434`)
- Tesseract OCR (for image-based PDF processing)
- System libraries for PDF processing

### Installation

1. **Clone the repository:**
```bash
git clone https://github.com/Younes-Lougnidi/chatbot-backend.git
cd chatbot-backend
```

2. **Create a virtual environment:**
```bash
python -m venv venv
source venv/bin/activate  # On Windows: venv\Scripts\activate
```

3. **Install dependencies:**
```bash
pip install -r requirements.txt
```

### System Dependencies

**On Ubuntu/Debian:**
```bash
sudo apt-get install tesseract-ocr libpoppler-cpp-dev
```

**On macOS:**
```bash
brew install tesseract poppler
```

**On Windows:**
- Install [Tesseract OCR](https://github.com/UB-Mannheim/tesseract/wiki)
- Install [Poppler](https://github.com/oschwartz10612/poppler-windows/releases/)

## 📦 Dependencies

| Package | Version | Purpose |
|---------|---------|---------|
| flask | Latest | Web framework for REST API |
| flask-cors | Latest | Cross-Origin Resource Sharing |
| requests | Latest | HTTP client library |
| sentence-transformers | Latest | Generate embeddings for documents |
| faiss-cpu | Latest | Vector similarity search |
| langchain | Latest | Document processing and text splitting |
| PyMuPDF (fitz) | Latest | PDF text extraction |
| pdf2image | Latest | Convert PDF to images for OCR |
| pytesseract | Latest | Optical Character Recognition |
| opencv-python | Latest | Image preprocessing |
| numpy | Latest | Numerical computing |
| ftfy | Latest | Text encoding fixes |
| unicodedata | Standard | Unicode normalization |

See `requirements.txt` for exact versions.

## 🔧 Configuration

### Environment Variables

Default configuration is hardcoded. To modify:

- **Ollama URL:** Edit `OLLAMA_URL` in `app.py` (default: `http://localhost:11434/api/chat`)
- **Model:** Change `"llama3.1"` in `app.py` to your desired Ollama model
- **Embedding Model:** Edit `SentenceTransformer` model in `vector_store.py` (default: `'multi-qa-mpnet-base-dot-v1'`)
- **Chunk Size:** Modify `chunk_size` in `pdf_processor.py` (default: 800 characters)

### Setting Up PDFs

1. Place your PDF files in the `data/pdfs/` directory
2. Run the indexing script to build the vector index:

```bash
python vector_store.py
```

This will:
- Process all PDFs in `data/pdfs/`
- Extract and normalize text
- Create embeddings
- Save FAISS index to `data/pdf.index`
- Save metadata to `data/pdf_metadata.pkl`

## 📝 API Endpoints

### Health Check
```http
GET /
```
Returns: `{"message": "Backend is running !"}`

### Chat
```http
POST /chat
Content-Type: application/json

{
  "text": "Your question here",
  "session_id": "optional_session_id"
}
```
Returns: Streaming response with chatbot reply

### Stop Generation
```http
POST /stop
Content-Type: application/json

{
  "session_id": "session_id"
}
```
Stops ongoing generation for a specific session.

### Chat History
```http
GET /history
```
Returns: Array of all chat messages with timestamps

### Clear History
```http
DELETE /history
```
Clears all chat history.

## 🏃 Running the Application

### 1. Start Ollama
```bash
ollama serve
# In another terminal, pull a model if not already available:
ollama pull llama3.1
```

### 2. Build the Vector Index (First Time Only)
```bash
python vector_store.py
```

### 3. Start the Flask Server
```bash
python app.py
```

The server will run on `http://localhost:5000`

## 📚 How It Works

1. **PDF Processing:** PDFs are processed using PyMuPDF for structured text or Tesseract OCR for scanned documents
2. **Text Normalization:** Text is normalized to handle special characters and encodings
3. **Chunking:** Documents are split into overlapping chunks for better semantic search
4. **Embedding:** Text chunks are converted to vector embeddings using sentence transformers
5. **Indexing:** Embeddings are indexed using FAISS for fast similarity search
6. **RAG:** When a user asks a question, relevant PDF chunks are retrieved and used as context for the LLM
7. **Streaming:** Responses are streamed back to the client in real-time

## 🎯 Key Features

- ✅ Local LLM execution with Ollama
- ✅ RAG-based question answering
- ✅ Dual text extraction (structured + OCR)
- ✅ Multi-language support (French + English)
- ✅ Streaming API responses
- ✅ Session-based conversation management
- ✅ Chat history persistence
- ✅ CORS-enabled for frontend integration

## 🔍 Example Usage

```python
import requests
import json

BASE_URL = "http://localhost:5000"

# Ask a question
response = requests.post(
    f"{BASE_URL}/chat",
    json={
        "text": "What are the main concepts in the course?",
        "session_id": "user_123"
    },
    stream=True
)

# Stream the response
for line in response.iter_lines():
    if line:
        print(line.decode('utf-8'), end='', flush=True)

# Get chat history
history = requests.get(f"{BASE_URL}/history").json()
print(json.dumps(history, indent=2))
```

## 📁 Generated Files

After running the application:
- `data/pdf.index` - FAISS vector index
- `data/pdf_metadata.pkl` - Document metadata
- `chat_history.json` - Conversation history (one JSON object per line)

## ⚙️ Technical Details

- **Vector Store:** FAISS (Facebook AI Similarity Search)
- **Embeddings:** Sentence-Transformers (multi-qa-mpnet-base-dot-v1)
- **LLM:** Ollama with Llama 3.1
- **Text Splitting:** LangChain RecursiveCharacterTextSplitter
- **Framework:** Flask with CORS support
- **Streaming:** Server-Sent Events (SSE)

## 📄 License

This project is provided as-is for personal and educational use.

---

**Author:** Younes Lougnidi  
**Project Type:** Personal Project  
**Last Updated:** 2026
