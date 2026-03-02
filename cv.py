# RAG with Ollama and Streamlit
import streamlit as st
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.memory import ConversationBufferMemory
from langchain.chains import ConversationalRetrievalChain
from langchain_community.llms import Ollama
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from PyPDF2 import PdfReader
import os
from docx import Document
import re
import numpy as np
import faiss

load_dotenv()

llm = Ollama(
    model="llama3.2:latest",
    temperature=0.3
)

def read_pdf(file_path):
    reader = PdfReader(file_path)
    text = ""
    for page in reader.pages:
        text += page.extract_text()
    return text

def read_docx(file_path):
    doc = Document(file_path)
    text = ""
    for para in doc.paragraphs:
        text += para.text + "\n"
    return text

def cv_preprocess(file_path, file_type=None):
    # If file_type is provided, use it; otherwise, detect from extension
    if file_type:
        if file_type in ['pdf', 'application/pdf']:
            return read_pdf(file_path)
        elif file_type in ['docx', 'application/vnd.openxmlformats-officedocument.wordprocessingml.document']:
            return read_docx(file_path)
        else:
            raise ValueError(f"Unsupported file format: {file_type}. Please upload a PDF or DOCX file.")
    else:
        if file_path.endswith('.pdf'):
            return read_pdf(file_path)
        elif file_path.endswith('.docx'):
            return read_docx(file_path)
        else:
            raise ValueError("Unsupported file format. Please upload a PDF or DOCX file.")
    
def clean_text(text):
    # Remove extra whitespace and newlines
    text = re.sub(r'\s+', ' ', text).strip()
    return text

def anonymize(text):
    text = re.sub(r"\b(he|she|male|female|age|years old)\b", "", text, flags=re.IGNORECASE)
    return text

def chunk_text(text):
    chunk_text_splitter = RecursiveCharacterTextSplitter(chunk_size=300, chunk_overlap=50)
    chunks = chunk_text_splitter.create_documents([text])
    return chunks

embedding_model= HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")

def embed_texts(texts):
    return embedding_model.encode(
        texts,
        normalize_embeddings=True,
        batch_size=32
    )

# Initialize vector store components
def create_vector_store(dimension=384):
    """Create a new FAISS index and metadata list."""
    index = faiss.IndexFlatIP(dimension)
    metadata = []
    return index, metadata

def add_embeddings(index, metadata, embeddings, meta):
    """Add embeddings and their metadata to the vector store."""
    embeddings = np.array(embeddings).astype("float32")
    index.add(embeddings)
    metadata.extend(meta)
    return index, metadata

def search_embeddings(index, metadata, query_embedding, k=5):
    """Search for similar embeddings in the vector store."""
    query_embedding = np.array([query_embedding]).astype("float32")
    scores, indices = index.search(query_embedding, k)
    
    results = []
    for score, idx in zip(scores[0], indices[0]):
        results.append({
            "score": float(score),
            "metadata": metadata[idx]
        })
    return results


def generate_response(job_description, resume_text, similarity_score):
    prompt = f"""
You are an AI hiring assistant that evaluates resumes based on job requirements.

Job Description:
{job_description}

Candidate Resume:
{resume_text}

Semantic Similarity Score: {similarity_score}

1. Explain the match quality.
2. List missing skills.
3. Give a final hiring score from 1 to 10.
4. Be concise and structured.
"""
    return llm.invoke(prompt)

def main():
    st.set_page_config(page_title="AI Resume Screener", layout="wide")
    st.title("🧠 AI Resume Screening System")

    st.sidebar.header("Upload Data")

    job_file = st.sidebar.file_uploader("Upload Job Description (PDF/DOCX)", type=["pdf", "docx"])
    cv_files = st.sidebar.file_uploader("Upload CVs", type=["pdf", "docx"], accept_multiple_files=True)

    if job_file is not None and cv_files:

        st.info("Processing job description and CVs...")

        if not job_file or not cv_files:
            st.warning("Please upload both job description and at least one CV.")
            return

        # 🔹 Read Job Description
        job_extension = os.path.splitext(job_file.name)[1]
        temp_job_path = f"temp_job{job_extension}"
        with open(temp_job_path, "wb") as f:
            f.write(job_file.getbuffer())

        job_text = cv_preprocess(temp_job_path)
        
        # Clean up temp file
        os.remove(temp_job_path)
        job_text = clean_text(anonymize(job_text))

        # 🔹 Create Vector Store
        index, metadata = create_vector_store()

        st.info("Processing CVs...")

        # 🔹 Process Each CV
        for cv in cv_files:
            cv_extension = os.path.splitext(cv.name)[1]
            temp_cv_path = f"temp_cv_{cv.name}"
            
            with open(temp_cv_path, "wb") as f:
                f.write(cv.getbuffer())

            cv_text = cv_preprocess(temp_cv_path)
            
            # Clean up temp file after processing
            os.remove(temp_cv_path)
            cv_text = clean_text(anonymize(cv_text))

            chunks = chunk_text(cv_text)
            chunk_texts = [doc.page_content for doc in chunks]

            embeddings = embedding_model.embed_documents(chunk_texts)

            meta = [{"candidate_name": cv.name, "text": chunk} for chunk in chunk_texts]

            index, metadata = add_embeddings(index, metadata, embeddings, meta)

        # 🔹 Embed Job Description
        job_embedding = embedding_model.embed_query(job_text)

        # 🔹 Search Top Matches
        results = search_embeddings(index, metadata, job_embedding, k=5)

        st.success("Screening Completed ✅")

        # 🔹 Display Results
        for i, result in enumerate(results):

            st.subheader(f"Candidate: {result['metadata']['candidate_name']}")
            st.write(f"Similarity Score: {round(result['score'], 3)}")

            explanation = generate_response(
                job_text,
                result["metadata"]["text"],
                round(result["score"], 3)
            )

            st.write("### AI Evaluation:")
            st.write(explanation)

            st.markdown("---")


if __name__ == "__main__":
    main()

