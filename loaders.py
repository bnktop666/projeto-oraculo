import streamlit as st
from pathlib import Path
from langchain_openai import ChatOpenAI
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.messages import HumanMessage, AIMessage
from dotenv import load_dotenv
from openai import OpenAI
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_community.document_loaders import (WebBaseLoader, 
                                                  YoutubeLoader, 
                                                  CSVLoader, 
                                                  PyPDFLoader, 
                                                  TextLoader)

from dotenv import load_dotenv
load_dotenv()

BASE_DIR = Path(__file__).resolve().parent
csv_path = BASE_DIR / "arquivos" / "01 Spotify.csv"

def carrega_site(url):
    loader = WebBaseLoader(url)
    lista_documentos = loader.load()
    documento = '\n\n'.join([doc.page_content for doc in lista_documentos])
    return documento

def carrega_video(video_id):
    loader = YoutubeLoader(video_id, add_video_info=False, language=['pt'])
    lista_documentos = loader.load()
    documento = '\n\n'.join([doc.page_content for doc in lista_documentos])
    return documento

def carrega_csv(caminho):
    loader = CSVLoader(file_path=str(caminho), encoding="utf-8")
    lista_documentos = loader.load()
    documento = '\n\n'.join([doc.page_content for doc in lista_documentos])
    return documento

def carrega_pdf(caminho):
    loader = PyPDFLoader(file_path=str(caminho))
    lista_documentos = loader.load()
    documento = '\n\n'.join([doc.page_content for doc in lista_documentos])
    return documento

def carrega_txt(caminho):
    loader = TextLoader(file_path=str(caminho))
    lista_documentos = loader.load()
    documento = '\n\n'.join([doc.page_content for doc in lista_documentos])
    return documento


#arquivo = carrega_csv(csv_path)
#print(arquivo)

#site = carrega_site(url)
#print(site)
#documento = carrega_video(video_id)   
#print(documento)