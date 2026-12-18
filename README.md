# 📄 AgentDoc – AI-Powered PDF Chatbot

An AI-powered document assistant that allows users to upload PDF files and interact with their content using natural language. Built using Retrieval-Augmented Generation (RAG), AgentDoc retrieves relevant information from uploaded documents and generates context-aware answers using Google's Gemini AI.

## 🚀 Live Demo

🔗 **Try AgentDoc here:**  
https://agentdoc-9jy5.onrender.com/

Upload a PDF, ask questions about its content, and get AI-generated answers based on the document.

---

## ✨ Features

- **PDF Upload:** Upload PDF documents directly through the web interface.
- **Document Processing:** Extracts text from PDFs and splits it into smaller chunks.
- **Semantic Search:** Retrieves relevant document sections based on user queries.
- **AI-Powered Answers:** Uses Google Gemini to generate contextual responses.
- **Source References:** Displays relevant source content and page information.
- **Interactive Interface:** Simple and user-friendly interface built with Gradio.
- **Session-Based Processing:** Maintains separate document contexts for individual user sessions.

---

## 🛠️ Tech Stack

| Technology | Purpose |
|---|---|
| Python | Backend development |
| Gradio | Interactive web interface |
| LangChain | RAG application framework |
| Google Gemini | AI-powered answer generation |
| ChromaDB | Vector database |
| Hugging Face / Google Embeddings | Text embedding generation |
| PyPDF | PDF text extraction |
| Render | Application hosting |

---

## 🧠 How It Works

AgentDoc follows a Retrieval-Augmented Generation (RAG) workflow.

1. **Upload PDF:** The user uploads a PDF document.
2. **Text Extraction:** The application extracts text from the uploaded document.
3. **Text Chunking:** Extracted text is divided into smaller chunks for efficient retrieval.
4. **Embedding Generation:** Text chunks are converted into vector embeddings.
5. **Vector Storage:** Embeddings are stored in ChromaDB.
6. **User Query:** The user asks a question related to the uploaded document.
7. **Context Retrieval:** Relevant document chunks are retrieved using semantic similarity search.
8. **Answer Generation:** Google Gemini uses the retrieved context to generate an answer.

---

## 📂 Project Structure

```text
AgentDoc/
│
├── dochatapp.py          # Main Gradio application
├── requirements.txt      # Python dependencies
├── .env                  # Environment variables (not committed)
├── .gitignore            # Git ignored files
└── README.md             # Project documentation
