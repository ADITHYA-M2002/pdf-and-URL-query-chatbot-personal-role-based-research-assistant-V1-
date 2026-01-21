import streamlit as st
import os
from dotenv import load_dotenv
import google.generativeai as genai
from langchain_google_genai import GoogleGenerativeAIEmbeddings, ChatGoogleGenerativeAI
from langchain.chains import create_history_aware_retriever, create_retrieval_chain
from langchain.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain.chains.combine_documents import create_stuff_documents_chain
from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.documents import Document
from langchain.vectorstores import FAISS
import hashlib
import diskcache

from PDF_handler import get_pdf_text, get_chunks, get_vectorstore_from_pdf_chunks
from URL_handler import get_vectorstore_from_url

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))
embedding_cache = diskcache.Cache("./embedding_cache")


def get_context_retriever_chain(vector_store):
    llm = ChatGoogleGenerativeAI(model="gemini-2.0-flash", temperature=0.3)
    retriever = vector_store.as_retriever()

    prompt = ChatPromptTemplate.from_messages([
        MessagesPlaceholder(variable_name="chat_history"),
        ("user", "{input}"),
        ("user", "Given the above conversation, generate a search query to look up information relevant to above conversation")
    ])
    return create_history_aware_retriever(llm, retriever, prompt)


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
    vectorstores = []
    if "pdf_vectorstore" in st.session_state:
        vectorstores.append(st.session_state.pdf_vectorstore)
    if "url_vectorstore" in st.session_state:
        vectorstores.append(st.session_state.url_vectorstore)

    if not vectorstores:
        return None

    base_vs = vectorstores[0]

    for vs in vectorstores[1:]:
        docs = vs.docstore._dict.values()
        new_docs = [Document(page_content=doc.page_content, metadata=doc.metadata) for doc in docs]
        embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001", google_api_key=os.getenv("GOOGLE_API_KEY"))
        temp_vs = FAISS.from_documents(new_docs, embeddings)
        base_vs.merge_from(temp_vs)

    return base_vs


# ========== Streamlit UI ==========
st.set_page_config(page_title="PDF & URL Chatbot")
st.title("Chat with PDFs & Websites")

with st.sidebar:
    st.header("Upload & Connect")
    pdf_docs = st.file_uploader("Upload PDF Files", accept_multiple_files=True)
    if st.button("Process PDFs") and pdf_docs:
        raw_text = get_pdf_text(pdf_docs)
        text_chunks = get_chunks(raw_text)
        st.session_state.pdf_vectorstore = get_vectorstore_from_pdf_chunks(text_chunks)
        st.success("PDFs processed and vector store created.")

    website_urls = st.text_area("Enter Website URLs (one per line)")
    if st.button("Connect Websites") and website_urls:
        urls = website_urls.strip().split("\n")
        vectorstores = [get_vectorstore_from_url(url.strip()) for url in urls if url.strip()]
        if vectorstores:
            base_vs = vectorstores[0]
            for vs in vectorstores[1:]:
                base_vs.merge_from(vs)
            st.session_state.url_vectorstore = base_vs
            st.success("Websites connected and combined into a vector store.")

if "chat_history" not in st.session_state:
    st.session_state.chat_history = [AIMessage(content="Hello! Ask me anything based on your uploaded PDFs or entered URL.")]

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
        st.session_state.chat_history.extend([HumanMessage(content=user_query), AIMessage(content=response['answer'])])

for message in st.session_state.chat_history:
    role = "ai" if isinstance(message, AIMessage) else "human"
    with st.chat_message(role):
        st.write(message.content)
