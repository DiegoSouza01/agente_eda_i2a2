import streamlit as st
import pandas as pd
import os
import io
import matplotlib.pyplot as plt
from typing import Any

# --- Bibliotecas do Agente ---
# CORREÇÃO: A importação correta para o agente especializado em DataFrames (agora experimental)
from langchain_experimental.agents.agent_toolkits import create_pandas_dataframe_agent 
from langchain_google_genai import ChatGoogleGenerativeAI
# --- FIM DAS IMPORTS ---

# --- 1. CONFIGURAÇÃO BÁSICA DO STREAMLIT E CHAVE DE API ---
st.set_page_config(page_title="Agente EDA Genérico I2A2", layout="wide")

st.title('🤖 Agente EDA Genérico (Desafio Extra I2A2)')
st.write('Seu assistente autônomo para Análise Exploratória de Dados em qualquer CSV.')

# Carregar a chave da API de forma segura
try:
    # 1. Extrai a chave de forma segura
    GEMINI_API_KEY_VALUE = st.secrets["GEMINI_API_KEY"]
    # 2. Define a variável de ambiente 
    os.environ["GEMINI_API_KEY"] = GEMINI_API_KEY_VALUE
except (AttributeError, KeyError):
    st.error("ERRO: Chave da API da Google AI ('GEMINI_API_KEY') não encontrada. Por favor, crie o arquivo .streamlit/secrets.toml com a chave.")
    st.stop()


# --- 2. GESTÃO DO ESTADO DA SESSÃO (MEMÓRIA) ---
if 'chat_history' not in st.session_state:
    st.session_state['chat_history'] = []
if 'dataframe' not in st.session_state:
    st.session_state['dataframe'] = None
if 'llm' not in st.session_state:
    st.session_state['llm'] = None 

# --- 4. FUNÇÕES DE CRIAÇÃO E EXECUÇÃO DO AGENTE ---

@st.cache_resource 
def get_llm():
    """Retorna o modelo Gemini cacheado."""
    return ChatGoogleGenerativeAI(
        model="gemini-2.5-flash", 
        temperature=0.0,
        google_api_key=GEMINI_API_KEY_VALUE 
    )

def agent_run(pergunta, df):
    """
    Executa o agente usando a ferramenta especializada PandasDataFrameTool.
    Esta abordagem resolve o NameError injetando o DF de forma robusta.
    """
    
    # 1. Recupera o LLM cacheado
    llm = get_llm()

    # 2. CHAVE DA SOLUÇÃO: Cria o AGENTE DE DATAFRAME
    executor = create_pandas_dataframe_agent(
        llm=llm,
        df=df, # O df é injetado diretamente aqui, resolvendo o NameError
        verbose=True,
        allow_dangerous_code=True, 
        max_iterations = 8,
        # Configurações do Executor para o Desafio (max_iterations para conclusão)
        agent_executor_kwargs={
            "handle_parsing_errors": True
        }
    )
    
    # 3. Formata a pergunta com instruções adicionais
    input_com_instrucoes = (
        f"{pergunta} Responda em Português e forneça conclusões claras. Use Matplotlib, salve o gráfico como 'temp_plot.png' e use plt.close() para limpar. "
        "Se gerar um gráfico, a resposta final DEVE mencionar 'temp_plot.png'."
    )
            
    with st.spinner(f"Agente pensando... Executando a análise para: '{pergunta}'"):
        # Chamada com o input formatado
        response = executor.invoke({"input": input_com_instrucoes})   
    
    return response['output']


# --- 5. INTERFACE DO STREAMLIT ---

# Área de Upload de Arquivo CSV
uploaded_file = st.file_uploader("1. Faça o upload do seu arquivo CSV", type="csv")

# Lógica para carregar 'creditcard.csv' para o desenvolvimento
if uploaded_file is None:
    try:
        if os.path.exists("creditcard.csv") and st.session_state['dataframe'] is None:
             st.session_state['dataframe'] = pd.read_csv("creditcard.csv")
             st.info("Arquivo 'creditcard.csv' carregado localmente para demonstração.")
    except Exception as e:
        st.warning(f"Não foi possível carregar 'creditcard.csv' automaticamente. Erro: {e}")

# Se o usuário fez upload de um novo arquivo, atualiza a sessão
if uploaded_file is not None:
    bytes_data = uploaded_file.getvalue()
    st.session_state['dataframe'] = pd.read_csv(io.BytesIO(bytes_data))
    st.session_state['chat_history'] = []
    st.success("Arquivo carregado com sucesso! Agora faça sua pergunta.")

df = st.session_state['dataframe']

if df is not None:
    st.subheader("2. Dados Carregados")
    st.dataframe(df.head())
    st.write(f"Linhas: {df.shape[0]}, Colunas: {df.shape[1]}")

    st.subheader("3. Faça sua Pergunta ao Agente")
    
    # --- INPUT DE PERGUNTA ---
    with st.form(key='chat_form', clear_on_submit=True): 
        pergunta_input = st.text_input("Qual análise você gostaria de fazer? (Ex: 'Qual a média de Amount?', 'Mostre um histograma de V1.')", key='input_text')
        submit_button = st.form_submit_button("Perguntar")

    # Execução do agente
    if submit_button and pergunta_input:
        
        # Executa o agente (passando apenas a pergunta e o DataFrame)
        resposta_do_agente = agent_run(pergunta_input, df)
        
        # Armazena no histórico (Memória)
        st.session_state['chat_history'].append({"user": pergunta_input, "agent": resposta_do_agente})

    # --- 6. EXIBIÇÃO DE RESULTADOS E HISTÓRICO ---
    st.subheader("Histórico e Conclusões")
    
    for chat in reversed(st.session_state['chat_history']):
        st.markdown(f"**Usuário:** {chat['user']}")
        
        resposta = chat['agent']

        # Lógica para exibir GRÁFICOS (Matplotlib)
        if os.path.exists("temp_plot.png"):
            st.image("temp_plot.png", caption="Gráfico Gerado pelo Agente")
            os.remove("temp_plot.png") 

        st.success(f"**Agente:** {resposta}")
        st.markdown("---")
        
else:
    st.info("Aguardando o upload de um arquivo CSV ou o carregamento automático de 'creditcard.csv'.")