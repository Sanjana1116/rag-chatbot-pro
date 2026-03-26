import streamlit as st
import os
from dotenv import load_dotenv
from langchain.vectorstores import Chroma
from langchain.embeddings import HuggingFaceEmbeddings
from langchain.chains import RetrievalQA
from langchain.chat_models import ChatGroq

load_dotenv()

st.set_page_config(page_title="RAG Chatbot", layout="wide")
st.title("🤖 RAG Chatbot (PDF Based)")

# Upload PDF
uploaded_file = st.file_uploader("Upload a PDF", type="pdf")

if uploaded_file:
    with open(f"uploads/{uploaded_file.name}", "wb") as f:
        f.write(uploaded_file.getbuffer())
    st.success("File uploaded successfully!")

# Load DB
def load_db():
    embeddings = HuggingFaceEmbeddings()
    vectordb = Chroma(
        persist_directory="db",
        embedding_function=embeddings
    )
    return vectordb

# Chat
query = st.text_input("Ask a question from your document")

if query:
    vectordb = load_db()

    qa = RetrievalQA.from_chain_type(
        llm=ChatGroq(
            groq_api_key=os.getenv("GROQ_API_KEY"),
            model_name="llama3-8b-8192"
        ),
        retriever=vectordb.as_retriever()
    )

    result = qa.run(query)
    st.write("### Answer:")
    st.write(result)
