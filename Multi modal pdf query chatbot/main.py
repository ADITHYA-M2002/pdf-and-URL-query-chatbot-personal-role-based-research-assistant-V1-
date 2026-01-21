import streamlit as st
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
import os
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
import google.generativeai as genai
from langchain.vectorstores import FAISS
from langchain.chains.question_answering import load_qa_chain
from langchain.prompts import PromptTemplate
from dotenv import load_dotenv
from langchain_community.document_loaders import WebBaseLoader
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.documents import Document
import hashlib
import diskcache
import uuid

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
embedding_cache = diskcache.Cache("./embedding_cache")

def get_cached_embedding(text, embedding_model):
    text_hash = hashlib.sha256(text.encode('utf-8')).hexdigest()
    if text_hash in embedding_cache:
        return embedding_cache[text_hash]
    else:
        embedding = embedding_model.embed_query(text)
        embedding_cache[text_hash] = embedding
        return embedding

# ========== PDF FUNCTIONS ==========
def get_pdf_text(pdf_docs):
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            text += page.extract_text()
    return text

def get_chunks(text):
    text_splitter = RecursiveCharacterTextSplitter(chunk_size=10000, chunk_overlap=1000)
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore_from_pdf_chunks(text_chunks):
    embedding_model = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    vectorstore = FAISS.from_texts(text_chunks, embedding=embedding_model)
    return vectorstore


# ========== URL FUNCTIONS ==========
def get_vectorstore_from_url(url):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    loader = WebBaseLoader(url)
    document = loader.load()
    text_splitter = RecursiveCharacterTextSplitter()
    document_chunks = text_splitter.split_documents(document)
    document_texts = [chunk.page_content for chunk in document_chunks]
    vectorstore = FAISS.from_texts(document_texts, embedding=embeddings)
    return vectorstore

# ========== COMBINED CHAT FUNCTIONS ==========
def get_context_retriever_chain(vector_store):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    retriever = vector_store.as_retriever()

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up information relevant to above conversation")
    ])

    retriever_chain = create_history_aware_retriever(llm, retriever, prompt)
    return retriever_chain

def get_conversational_rag_chain(retrieval_chain):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)

    prompt = ChatPromptTemplate.from_messages([
        ("system", "Answer the user's questions based on the below context:\n\n{context}"),
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}")
    ])

    stuff_document_chain = create_stuff_documents_chain(llm, prompt)
    return create_retrieval_chain(retrieval_chain, stuff_document_chain)

def get_combined_vectorstore():
    # vectorstores = []
    # if "pdf_vectorstore" in st.session_state:
    #     vectorstores.append(st.session_state.pdf_vectorstore)
    # if "url_vectorstore" in st.session_state:
    #     vectorstores.append(st.session_state.url_vectorstore)
    # if vectorstores:
    #     base_vs = vectorstores[0]
    #     for vs in vectorstores[1:]:
    #         base_vs.merge_from(vs)
    #     return base_vs
    # return None
    vectorstores = []
    if "pdf_vectorstore" in st.session_state:
        vectorstores.append(st.session_state.pdf_vectorstore)
    if "url_vectorstore" in st.session_state:
        vectorstores.append(st.session_state.url_vectorstore)

    if not vectorstores:
        return None

    base_vs = vectorstores[0]

    for vs in vectorstores[1:]:
        # Recreate the FAISS store to avoid ID conflicts
        docs = vs.docstore._dict.values()
        new_docs = []
        for doc in docs:
            new_doc = Document(page_content=doc.page_content, metadata=doc.metadata)
            new_docs.append(new_doc)
        embeddings = GoogleGenerativeAIEmbeddings(
            model="models/embedding-001",
            google_api_key=os.getenv("GOOGLE_API_KEY")
        )
        temp_vs = FAISS.from_documents(new_docs, embeddings)
        base_vs.merge_from(temp_vs)

    return base_vs

# ========== STREAMLIT APP ==========
st.set_page_config(page_title="PDF & URL Chatbot")
st.title("📄🔗 Chat with PDFs & Websites")

# Sidebar for file and URL inputs
with st.sidebar:
    st.header("Upload & Connect")

    # PDF Upload
    pdf_docs = st.file_uploader("Upload PDF Files", accept_multiple_files=True)
    if st.button("Process PDFs") and pdf_docs:
        raw_text = get_pdf_text(pdf_docs)
        text_chunks = get_chunks(raw_text)
        st.session_state.pdf_vectorstore = get_vectorstore_from_pdf_chunks(text_chunks)
        st.success("PDFs processed and vector store created.")

    # URL Input
    website_urls = st.text_area("Enter Website URLs (one per line)")
    if st.button("Connect Websites") and website_urls:
        urls = website_urls.strip().split("\n")
        vectorstores = []
        for url in urls:
            if url.strip():
                vectorstores.append(get_vectorstore_from_url(url.strip()))
        if vectorstores:
            base_vs = vectorstores[0]
            for vs in vectorstores[1:]:
                base_vs.merge_from(vs)
            st.session_state.url_vectorstore = base_vs
            st.success("Websites connected and combined into a vector store.")


# Initialize chat history
if "chat_history" not in st.session_state:
    st.session_state.chat_history = [AIMessage(content="Hello! Ask me anything based on your uploaded PDFs or entered URL.")]

# User input
user_query = st.chat_input("Type your question here...")
if user_query:
    combined_vectorstore = get_combined_vectorstore()
    if not combined_vectorstore:
        st.warning("Please upload PDFs or enter a URL to begin chatting.")
    else:
        retrieval_chain = get_context_retriever_chain(combined_vectorstore)
        conversational_rag = get_conversational_rag_chain(retrieval_chain)
        response = conversational_rag.invoke({
            "chat_history": st.session_state.chat_history,
            "input": user_query
        })

        st.session_state.chat_history.append(HumanMessage(content=user_query))
        st.session_state.chat_history.append(AIMessage(content=response['answer']))

# Display chat history
for message in st.session_state.chat_history:
    role = "ai" if isinstance(message, AIMessage) else "human"
    with st.chat_message(role):
        st.write(message.content)
