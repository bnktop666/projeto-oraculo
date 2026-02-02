import streamlit as st
import tempfile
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
from loaders import *

load_dotenv()

# CONSTANTES
TIPOS_ARQUIVOS = ['Site', 'URL do YouTube', 'PDF', 'CSV', 'TXT']

MODELOS = {'Groq':{
            'modelos': ['llama-3.3-70b-versatile0', 'llama-3.1-8b-instant', 'mistral-saba-24b'],
                 'chat': ChatGroq},
            'OpenAI': {
    'modelos': ['gpt-4.1-mini', 'gpt-5.2'],
    'chat': ChatOpenAI},
    'Gemini':{
            'modelos': ['gemini-2.5-flash', 'gemini-2.5-pro'],
                 'chat': ChatGoogleGenerativeAI},}

system_message = ''
# Prompt (isso NÃO é memória de UI; serve só para montar a conversa que vai pro modelo)

def carrega_arquivo(tipo_arquivo, arquivo):
    documento = None
    if tipo_arquivo == "Site":
        if not arquivo:
            st.error("Informe a URL do site.")
            return None        
        documento = carrega_site(arquivo)
    elif tipo_arquivo == "URL do YouTube":
        if not arquivo:
            st.error("Informe a URL do YouTube.")
            return None
        documento = carrega_video(arquivo)
    elif tipo_arquivo == "PDF":
        if arquivo is None:
            st.error("Faça upload de um PDF.")
            return None        
        with tempfile.NamedTemporaryFile(suffix = '.pdf', delete=False) as temp:
            temp.write(arquivo.read())
            nome_temp = temp.name
        documento = carrega_pdf(nome_temp)
    elif tipo_arquivo == "CSV":
        if arquivo is None:
            st.error("Faça upload de um CSV.")
            return None
        with tempfile.NamedTemporaryFile(suffix = '.csv', delete=False) as temp:
            temp.write(arquivo.read())
            nome_temp = temp.name
        documento = carrega_csv(nome_temp)  
    elif tipo_arquivo == "TXT":
        if arquivo is None:
            st.error("Faça upload de um TXT.")
            return None
        with tempfile.NamedTemporaryFile(suffix = '.txt', delete=False) as temp:
            temp.write(arquivo.read())
            nome_temp = temp.name
        documento = carrega_txt(nome_temp)
    else:
        st.error(f'Tipo de arquivo inválido: {tipo_arquivo}')
        return None
    return documento

def carrega_modelo(provedor, modelo, api_key, tipo_arquivo, arquivo):
    if not api_key:
        st.warning("Informe a API key antes de inicializar.")
        return
    documento = carrega_arquivo(tipo_arquivo, arquivo)
    if not documento:
        st.warning("Documento não carregado. Verifique o arquivo/URL.")
        return
    system_message = f'''Você é um assistente amigável chamado Oráculo.
    Você possui acesso às seguintes informações vindas
    do documento {tipo_arquivo}:

    ###

    {documento}

    ###

    Utilize as informações fornecidas para basear as suas respostas.

    Sempre que houver $ na sua saída, substitua por S.

    Se a informação do documento for algo como "Just a moment.... Enable JavaScript and cookies to continue
    sugira ao usuário carregar novamente o Oráculo.'''

    prompt = ChatPromptTemplate.from_messages([
    ("system", system_message),
    MessagesPlaceholder("history"),
    ("human", "{input}")])

    chat_cls = MODELOS[provedor]['chat']
    chat = chat_cls(model=modelo, api_key=api_key)
    chain = prompt | chat

    st.session_state['chain'] = chain
    st.success("Oráculo inicializado!")

def init_state():
    # Histórico simples para UI (padrão Streamlit)
    if "messages" not in st.session_state:
        st.session_state["messages"] = [
            {"role": "assistant", "content": "Olá! Como posso te ajudar hoje?"}
        ]

def render_chat():
    for m in st.session_state["messages"]:
        with st.chat_message(m["role"]):  # "user" ou "assistant"
            st.markdown(m["content"])

def ui_to_langchain_history(messages):
    """Converte o histórico da UI (dicts) para objetos HumanMessage/AIMessage do LangChain."""
    history = []
    for m in messages:
        if m["role"] == "user":
            history.append(HumanMessage(content=m["content"]))
        elif m["role"] == "assistant":
            history.append(AIMessage(content=m["content"]))
    return history

def pagina_chat():
    st.header('Bem-vindo ao GPtinho turbão 🧠💡', divider=True)

    init_state() #Iniciando o chat com uma mensagem
    render_chat() #Inputando o sistema de chat

    input_usuario = st.chat_input('Digite sua mensagem')
    if not input_usuario:
        return

    # 1) Salva e mostra mensagem do usuário
    st.session_state["messages"].append({"role": "user", "content": input_usuario})
    with st.chat_message("user"):
        st.markdown(input_usuario) #Mostrando na tela a mensagem do usuário

    # 2) Garante que o modelo foi inicializado
    if "chain" not in st.session_state:
        resposta = "⚠️ Clique em **Inicializar Oráculo** na sidebar antes de enviar mensagens."
        st.session_state["messages"].append({"role": "assistant", "content": resposta})
        with st.chat_message("assistant"):
            st.markdown(resposta)
        return

    chain = st.session_state["chain"]

    # 3) Converte histórico (sem a última msg do user) para LangChain
    history_lc = ui_to_langchain_history(st.session_state["messages"][:-1])

    # 5) Chama o modelo e pega texto puro
    ai_msg = chain.invoke({'history': history_lc, 'input':input_usuario})
    resposta = ai_msg.content if hasattr(ai_msg, "content") else str(ai_msg)

    # 6) Mostra e salva resposta
    st.session_state["messages"].append({"role": "assistant", "content": resposta})
    with st.chat_message("assistant"):
        st.markdown(resposta)

def sidebar(): #tudo que está dentro do with aparecerá na sidebar
    tabs = st.tabs(["Upload de Arquivos", "Seleção de Modelos"])

    with tabs[0]:
        tipo_arquivo = st.selectbox('Selecione o tipo de arquivo', TIPOS_ARQUIVOS)
        if tipo_arquivo == 'Site':
            arquivo = st.text_input('Digite a URL do Site')
        elif tipo_arquivo == 'URL do YouTube':
            arquivo = st.text_input('Digite a URL do vídeo do YouTube')
        elif tipo_arquivo == 'PDF':
            arquivo = st.file_uploader('Faça o upload do arquivo PDF', type=['pdf'])
        elif tipo_arquivo == 'CSV':
            arquivo = st.file_uploader('Faça o upload do arquivo CSV', type=['csv'])
        elif tipo_arquivo == 'TXT':
            arquivo = st.file_uploader('Faça o upload do arquivo TXT', type=['txt'])

    with tabs[1]:
        provedor = st.selectbox('Selecione o provedor dos modelos', list(MODELOS.keys()))
        modelo = st.selectbox('Selecione o modelo de linguagem', MODELOS[provedor]['modelos'])
        api_key = st.text_input(
            f'Cole a API key para o provedor {provedor}',
            value=st.session_state.get(f'api_key_{provedor}', ''),
            type="password"
        )
        st.session_state[f'api_key_{provedor}'] = api_key

        if st.button('Inicializar Oráculo', use_container_width=True):
            carrega_modelo(provedor, modelo, api_key, tipo_arquivo, arquivo)

    st.divider()
    if st.button("Limpar conversa", use_container_width=True):
        st.session_state["messages"] = [{"role": "assistant", "content": "Conversa limpa. Como posso ajudar?"}]
        st.rerun()

def main(): 
    pagina_chat()
    with st.sidebar:
        sidebar()

if __name__ == '__main__':
    main()

