from langchain_community.document_loaders import WebBaseLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from langchain.vectorstores import FAISS
import google.generativeai as genai
from dotenv import load_dotenv
import os

load_dotenv()
genai.configure(api_key=os.getenv("GOOGLE_API_KEY"))


def get_vectorstore_from_url(url):
    embeddings = GoogleGenerativeAIEmbeddings(model="models/embedding-001")
    loader = WebBaseLoader(url)
    document = loader.load()
    text_splitter = RecursiveCharacterTextSplitter()
    document_chunks = text_splitter.split_documents(document)
    document_texts = [chunk.page_content for chunk in document_chunks]
    return FAISS.from_texts(document_texts, embedding=embeddings)


def process_urls(urls_text):
    urls = urls_text.strip().split("\n")
    vectorstores = []
    for url in urls:
        if url.strip():
            vectorstores.append(get_url_vectorstore(url.strip()))
    if vectorstores:
        base_vs = vectorstores[0]
        for vs in vectorstores[1:]:
            base_vs.merge_from(vs)
        return base_vs
    return None