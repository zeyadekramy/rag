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

load_dotenv()

def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_text_chunks(text):
    # Using RecursiveCharacterTextSplitter for better chunking
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=500,  # Smaller chunks for better precision
        chunk_overlap=100,  # More overlap to preserve context
        length_function=len,
        separators=["\n\n", "\n", ". ", " ", ""]  # Better splitting hierarchy
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    embeddings = HuggingFaceEmbeddings(model_name="sentence-transformers/all-MiniLM-L6-v2")
    vectorstore = FAISS.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

def get_conversation_chain(vectorstore):
    llm = Ollama(
        model="llama3.2:latest",
        temperature=0.3
    )
    
    # Create a custom prompt that guides the model better
    
    
    prompt_template = """Use the following pieces of context to answer the question at the end. 
    If you can find the answer in the context, provide a detailed response based on that information.
    If you cannot find the answer, say "I cannot find this information in the provided documents."
    
    Context: {context}
    
    Question: {question}
    
    Detailed Answer:"""
    
    PROMPT = PromptTemplate(
        template=prompt_template, input_variables=["context", "question"]
    )
    
    memory = ConversationBufferMemory(
        memory_key='chat_history', 
        return_messages=True,
        output_key='answer'
    )
    
    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(search_kwargs={"k": 4}),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT}
    )
    return conversation_chain

def generate_summary_and_concepts(full_text):
    """Generate a comprehensive summary and key concepts from the PDF text"""
    llm = Ollama(
        model="llama3.2:latest",
        temperature=0.3
    )
    
    # Limit text to avoid token limits (take first 4000 characters for summary)
    truncated_text = full_text[:4000] if len(full_text) > 4000 else full_text
    
    summary_prompt = f"""Analyze the following document and provide:

1. A comprehensive summary (3-5 paragraphs)
2. Key concepts and main ideas (bullet points)
3. Important definitions or terms explained

Document:
{truncated_text}

Please structure your response clearly with sections for Summary, Key Concepts, and Explanations."""
    
    try:
        response = llm.invoke(summary_prompt)
        return response
    except Exception as e:
        return f"Error generating summary: {str(e)}"

def generate_questions(full_text):
    """Generate various types of questions from the PDF content"""
    llm = Ollama(
        model="llama3.2:latest",
        temperature=0.5
    )
    
    # Limit text to avoid token limits
    truncated_text = full_text[:4000] if len(full_text) > 4000 else full_text
    
    questions_prompt = f"""Based on the following document, generate a comprehensive set of questions:

1. Multiple Choice Questions (5 questions with 4 options each, indicate correct answer)
2. Short Answer Questions (5 questions)
3. Essay/Discussion Questions (3 questions)

Document:
{truncated_text}

Please format your response clearly with sections for each question type."""
    
    try:
        response = llm.invoke(questions_prompt)
        return response
    except Exception as e:
        return f"Error generating questions: {str(e)}"

def main():
    st.set_page_config(
        page_title="📚 Multi-Functional RAG PDF Assistant",
        page_icon="🤖",
        layout="wide",
        initial_sidebar_state="expanded"
    )
    
    st.markdown("""
        <style>
        .main {
            padding: 2rem;
        }
        .stButton>button {
            width: 100%;
            background-color: #4CAF50;
            color: white;
            padding: 0.5rem;
            border-radius: 5px;
            border: none;
            font-weight: bold;
        }
        .stButton>button:hover {
            background-color: #45a049;
        }
        </style>
    """, unsafe_allow_html=True)
    
    # Initialize session state
    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = []
    if "processed_docs" not in st.session_state:
        st.session_state.processed_docs = []
    if "vectorstore" not in st.session_state:
        st.session_state.vectorstore = None
    if "raw_text" not in st.session_state:
        st.session_state.raw_text = ""
    if "summary" not in st.session_state:
        st.session_state.summary = None
    if "questions" not in st.session_state:
        st.session_state.questions = None
    
    st.title("🤖 Multi-Functional RAG PDF Assistant")
    st.markdown("### Analyze, Summarize, Chat, and Generate Questions from your PDFs!")
    st.markdown("---")
    
    # Sidebar for document upload
    with st.sidebar:
        st.header("📁 Document Upload")
        st.markdown("Upload one or more PDF files to analyze them.")
        
        pdf_docs = st.file_uploader(
            "Choose PDF files",
            type=['pdf'],
            accept_multiple_files=True,
            help="You can upload multiple PDF files at once"
        )
        
        if st.button("🔄 Process Documents"):
            if pdf_docs:
                with st.spinner("Processing your documents..."):
                    try:
                        raw_text = get_pdf_text(pdf_docs)
                        st.session_state.raw_text = raw_text
                        
                        text_chunks = get_text_chunks(raw_text)
                        
                        # Show chunk statistics
                        st.info(f"📊 Created {len(text_chunks)} chunks from your documents")
                        
                        vectorstore = get_vectorstore(text_chunks)
                        st.session_state.vectorstore = vectorstore
                        st.session_state.conversation = get_conversation_chain(vectorstore)
                        st.session_state.processed_docs = [doc.name for doc in pdf_docs]
                        
                        # Reset summary and questions when new docs are uploaded
                        st.session_state.summary = None
                        st.session_state.questions = None
                        
                        st.success(f"✅ Successfully processed {len(pdf_docs)} document(s)!")
                    except Exception as e:
                        st.error(f"❌ Error processing documents: {str(e)}")
            else:
                st.warning("⚠️ Please upload at least one PDF file.")
        
        if st.session_state.processed_docs:
            st.markdown("---")
            st.subheader("📄 Processed Documents")
            for doc in st.session_state.processed_docs:
                st.markdown(f"✓ {doc}")
        
        if st.session_state.chat_history:
            st.markdown("---")
            if st.button("🗑️ Clear Chat History"):
                st.session_state.chat_history = []
                st.rerun()
    
    # Main content area with tabs
    if not st.session_state.processed_docs:
        st.info("""
        👈 **Get Started:**
        1. Upload one or more PDF files using the sidebar
        2. Click "Process Documents" to analyze them
        3. Choose from the tabs above:
           - **💬 Q&A Chat**: Ask questions about your documents
           - **📝 Summary & Key Concepts**: Get a comprehensive summary and key concepts
           - **❓ Generate Questions**: Generate practice questions from your documents
        
        **Note:** Make sure Ollama is running with llama3.2 model.
        Run: `ollama pull llama3.2` if you haven't already.
        """)
    else:
        # Create tabs for different functionalities
        tab1, tab2, tab3 = st.tabs(["💬 Q&A Chat", "📝 Summary & Key Concepts", "❓ Generate Questions"])
        
        # Tab 1: Q&A Chat (existing functionality)
        with tab1:
            st.subheader("💬 Chat with Your Documents")
            
            if st.session_state.chat_history:
                for i, message in enumerate(st.session_state.chat_history):
                    if i % 2 == 0:
                        with st.chat_message("user"):
                            st.write(message.content)
                    else:
                        with st.chat_message("assistant"):
                            st.write(message.content)
            
            user_question = st.chat_input("Ask a question about your documents...")
            
            if user_question:
                with st.chat_message("user"):
                    st.write(user_question)
                
                if st.session_state.conversation is None:
                    with st.chat_message("assistant"):
                        st.warning("⚠️ Please upload and process PDF documents first!")
                else:
                    with st.spinner("Thinking..."):
                        try:
                            response = st.session_state.conversation({'question': user_question})
                            st.session_state.chat_history = response['chat_history']
                            
                            with st.chat_message("assistant"):
                                # Display the answer
                                st.write(response['answer'])
                                
                                # Optionally show sources
                                if 'source_documents' in response and response['source_documents']:
                                    with st.expander("📚 View Sources"):
                                        for i, doc in enumerate(response['source_documents'][:3]):
                                            st.write(f"**Source {i+1}:**")
                                            st.write(doc.page_content[:400])
                                            st.write("---")
                        except Exception as e:
                            with st.chat_message("assistant"):
                                st.error(f"❌ Error: {str(e)}")
        
        # Tab 2: Summary & Key Concepts
        with tab2:
            st.subheader("📝 Document Summary & Key Concepts")
            st.markdown("Generate a comprehensive summary and extract key concepts from your documents.")
            
            col1, col2 = st.columns([1, 4])
            with col1:
                generate_summary_btn = st.button("🔍 Generate Summary", use_container_width=True)
            
            if generate_summary_btn:
                with st.spinner("Analyzing document and generating summary..."):
                    try:
                        summary = generate_summary_and_concepts(st.session_state.raw_text)
                        st.session_state.summary = summary
                    except Exception as e:
                        st.error(f"❌ Error generating summary: {str(e)}")
            
            if st.session_state.summary:
                st.markdown("---")
                st.markdown("### 📄 Analysis Result")
                st.markdown(st.session_state.summary)
                
                # Option to download summary
                st.download_button(
                    label="💾 Download Summary",
                    data=st.session_state.summary,
                    file_name="document_summary.txt",
                    mime="text/plain"
                )
        
        # Tab 3: Generate Questions
        with tab3:
            st.subheader("❓ Generate Practice Questions")
            st.markdown("Generate various types of questions from your document for study or assessment purposes.")
            
            col1, col2 = st.columns([1, 4])
            with col1:
                generate_questions_btn = st.button("📝 Generate Questions", use_container_width=True)
            
            if generate_questions_btn:
                with st.spinner("Generating questions from document..."):
                    try:
                        questions = generate_questions(st.session_state.raw_text)
                        st.session_state.questions = questions
                    except Exception as e:
                        st.error(f"❌ Error generating questions: {str(e)}")
            
            if st.session_state.questions:
                st.markdown("---")
                st.markdown("### 📋 Generated Questions")
                st.markdown(st.session_state.questions)
                
                # Option to download questions
                st.download_button(
                    label="💾 Download Questions",
                    data=st.session_state.questions,
                    file_name="generated_questions.txt",
                    mime="text/plain"
                )

if __name__ == '__main__':
    main()