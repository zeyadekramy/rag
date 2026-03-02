# 📚 RAG PDF Chatbot

A full-featured web application that allows you to chat with multiple PDF documents using RAG (Retrieval-Augmented Generation) technology.

## ✨ Features

- 📄 **Multiple PDF Support**: Upload and process multiple PDF files at once
- 💬 **Interactive Chat Interface**: Modern chat UI for natural conversations
- 🧠 **Smart Retrieval**: Uses FAISS vector store for efficient document retrieval
- 🎨 **Beautiful UI**: Clean and responsive Streamlit interface
- 💾 **Chat History**: Maintains conversation context across questions
- 🔄 **Real-time Processing**: Process documents on-the-fly

## 🚀 Getting Started

### Prerequisites

- Python 3.8 or higher
- OpenAI API key

### Installation

1. Clone the repository or download the files

2. Install dependencies:
```bash
pip install -r requirements.txt
```

3. Set up your environment variables:
   - Copy `.env.example` to `.env`
   - Add your OpenAI API key to the `.env` file:
   ```
   OPENAI_API_KEY=your_actual_api_key_here
   ```

### Running the Application

Run the Streamlit app:
```bash
streamlit run app.py
```

The application will open in your browser at `http://localhost:8501`

## 📖 How to Use

1. **Upload PDFs**: Use the sidebar to upload one or more PDF files
2. **Process Documents**: Click the "Process Documents" button to analyze your PDFs
3. **Ask Questions**: Type your questions in the chat input and get answers based on your documents
4. **Clear History**: Use the "Clear Chat History" button to start a fresh conversation

## 🛠️ Technologies Used

- **Streamlit**: Web application framework
- **LangChain**: LLM orchestration framework
- **OpenAI**: Language model API
- **FAISS**: Vector database for similarity search
- **PyPDF2**: PDF text extraction
- **HuggingFace**: Alternative embedding models

## 📝 Configuration

You can modify the following in `app.py`:
- Chunk size and overlap in `get_text_chunks()`
- Embedding model in `get_vectorstore()`
- LLM model in `get_conversation_chain()`

## 🌐 Deployment

To deploy as a public website, you can use:
- **Streamlit Cloud**: Free hosting for Streamlit apps
- **Heroku**: Cloud platform
- **AWS/GCP/Azure**: Cloud providers
- **Docker**: Containerize the application

## 🔒 Security Note

Never commit your `.env` file with actual API keys. Keep it local and add it to `.gitignore`.

## 📄 License

This project is open source and available for personal and commercial use.
