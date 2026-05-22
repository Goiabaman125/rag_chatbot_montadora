"""
=================================================================
PROTÓTIPO RAG - GRUPO 2: MONTADORA DE VEÍCULOS (VERSÃO GROQ + STREAMLIT)
Cenário: Defeito no software de frenagem
Python: 3.11.x
Stack: LangChain + Groq + FAISS + HuggingFace Embeddings + Streamlit
=================================================================

INSTALAÇÃO:
    pip install streamlit
    pip install python-dotenv
    pip install groq
    
    pip install langchain
    pip install langchain-groq
    pip install langchain-community
    pip install langchain-text-splitters
    
    pip install faiss-cpu
    pip install sentence-transformers

EXECUÇÃO:
    streamlit run rag_chatbot_groq.py

CONFIGURAÇÃO:
    Crie um arquivo .env na raiz do projeto:
    
    GROQ_API_KEY="sua_chave_groq_aqui"
    
    Para obter uma chave Groq:
    1. Acesse https://console.groq.com
    2. Crie uma conta gratuita
    3. Gere uma API Key em "API Keys"
"""

# =================================================================
# IMPORTS
# =================================================================

import os
import sys
import hashlib
import json
import logging
from pathlib import Path
from datetime import datetime
from typing import Optional, Tuple

import streamlit as st
from dotenv import load_dotenv

# LangChain + Groq
from langchain_groq import ChatGroq
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain.chains import RetrievalQA
from langchain_core.prompts import PromptTemplate

# =================================================================
# CONFIGURAÇÃO DE LOGGING
# =================================================================

logging.basicConfig(
    level=logging.INFO,
    format='%(asctime)s - %(name)s - %(levelname)s - %(message)s'
)
logger = logging.getLogger(__name__)

# =================================================================
# CONFIGURAÇÃO DA PÁGINA STREAMLIT
# =================================================================

st.set_page_config(
    page_title="Velocity Motors - Recall 045",
    page_icon="🚗",
    layout="wide",
    initial_sidebar_state="expanded"
)

# =================================================================
# CARREGA VARIÁVEIS DE AMBIENTE DO ARQUIVO .env
# =================================================================

load_dotenv()
GROQ_API_KEY = os.getenv("GROQ_API_KEY")

# =================================================================
# CONSTANTES DO SISTEMA
# =================================================================

# Diretório para persistência do FAISS
FAISS_INDEX_DIR = Path("faiss_index")
FAISS_INDEX_FILE = FAISS_INDEX_DIR / "index.faiss"
FAISS_METADATA_FILE = FAISS_INDEX_DIR / "index.pkl"
FAISS_HASH_FILE = FAISS_INDEX_DIR / "documents_hash.json"

# Configuração do chunking
CHUNK_SIZE = 500
CHUNK_OVERLAP = 50

# Configuração do RetrievalQA
RETRIEVER_K = 3
LLM_TEMPERATURE = 0.1
LLM_MAX_TOKENS = 500

# =================================================================
# DOCUMENTOS (SIMULANDO PDFs DO PROFESSOR)
# =================================================================

documentos = [
    """
    BOLETIM TÉCNICO Nº 045/2024 - VELOCITY MOTORS

    ASSUNTO: Recall Preventivo - Sistema de Frenagem Eletrônica (SFE v2.1)

    MODELOS AFETADOS:
    Velocity Cross (2022-2024)
    Velocity SUV (2023-2024)

    CHASSIS:
    8A9B123456C789012 a 8A9B987654C321098

    DEFEITO:
    Bug no software SFE v2.1.

    Em baixa aderência (chuva, neve, gelo),
    existe latência de até 0.8 segundos na distribuição
    da força de frenagem.

    Isso pode aumentar a distância de parada
    em aproximadamente 12 metros a 60 km/h.

    AÇÃO:
    - Atualização para SFE v2.1.3
    - Verificação do sensor P0A1B
    - Teste de bancada

    PRAZO:
    30 dias

    CUSTO:
    Gratuito
    """,

    """
    COMUNICADO À IMPRENSA - Velocity Motors
    Data: 15/05/2024

    Recall preventivo de 12.450 unidades
    dos modelos Cross e SUV fabricados entre 2022 e 2024.

    O recall corrige um problema de software
    no sistema eletrônico de frenagem.

    Não existe risco imediato em condições normais de uso.

    Proprietários serão contatados.

    Atendimento mediante agendamento
    nas concessionárias autorizadas.

    Contato:
    0800-123-VELOCITY
    www.velocity.com.br/recall-045
    """,

    """
    LEGISLAÇÃO - CÓDIGO DE DEFESA DO CONSUMIDOR

    Art. 10:
    O fornecedor responde por vícios de qualidade.

    Art. 12:
    O consumidor tem direito à indenização
    independentemente de culpa.

    Art. 26:
    Prazo de decadência:
    - 30 dias para produtos não duráveis
    - 90 dias para produtos duráveis

    Resolução SENACON 487/2013:

    - Recall deve ser comunicado via mídia
    - Correspondência direta obrigatória
    - Reparo gratuito
    - Prazo máximo de 30 dias

    Caso o reparo ultrapasse 5 dias úteis,
    o cliente pode ter direito a carro reserva.

    Multa do PROCON:
    até R$ 3 milhões em caso de recusa.
    """,

    """
    FAQ INTERNO - CONCESSIONÁRIAS

    P:
    Cliente precisa parar de usar o carro?

    R:
    Não em condições normais.
    Recomenda-se cautela em chuva, neve e gelo.

    P:
    Quanto tempo leva a atualização?

    R:
    Aproximadamente 2 horas.
    Não é necessária desmontagem.

    P:
    Cliente possui direito a carro reserva?

    R:
    Sim, caso o reparo ultrapasse 5 dias úteis.

    P:
    Cliente sofreu acidente relacionado?

    R:
    Não admitir culpa.
    Registrar ocorrência e encaminhar ao jurídico.

    P:
    Atualização disponível em qualquer concessionária?

    R:
    Sim. Todas as 180 autorizadas estão habilitadas.

    P:
    Cliente não recebeu carta de recall?

    R:
    Verificar chassis no sistema
    e prosseguir normalmente.

    P:
    Qual a versão correta após atualização?

    R:
    SFE v2.1.3
    """,

    """
    PROTOCOLO DE ATENDIMENTO - RECALL 045

    1. RECEPÇÃO
    - Verificar chassis
    - Prioridade de atendimento em até 48h

    2. EXPLICAÇÃO
    Informar:
    - atualização gratuita
    - tempo médio de 2 horas
    - segurança em uso normal

    3. DURANTE O SERVIÇO
    - Fotografar painel antes/depois
    - Gerar relatório
    - Coletar assinatura do cliente

    4. PÓS-SERVIÇO
    - Pesquisa de satisfação em 7 dias
    - Monitoramento PROCON

    CONTATOS:
    Central Técnica:
    (11) 3456-7890

    Jurídico:
    juridico@velocity.com.br

    Comunicação:
    imprensa@velocity.com.br
    """
]

# =================================================================
# PERGUNTAS SUGERIDAS
# =================================================================

PERGUNTAS_SUGERIDAS = [
    "Meu carro está na lista do recall?",
    "O defeito é perigoso?",
    "Preciso parar de dirigir?",
    "Quanto tempo leva o conserto?",
    "O reparo é gratuito?",
    "Tenho direito a carro reserva?",
    "O que fazer se sofri um acidente?",
    "Quais são os modelos afetados?",
    "Como agendar o reparo?",
]

# =================================================================
# FUNÇÕES DE GERENCIAMENTO DO FAISS
# =================================================================

def calcular_hash_documentos(documentos: list) -> str:
    """
    Calcula hash SHA256 dos documentos para detectar mudanças.
    
    Args:
        documentos: Lista de strings com conteúdo dos documentos
        
    Returns:
        String hash hexadecimal
    """
    conteudo_concatenado = "".join(documentos).encode('utf-8')
    return hashlib.sha256(conteudo_concatenado).hexdigest()


def salvar_hash_documentos(hash_atual: str) -> None:
    """
    Salva o hash dos documentos em arquivo JSON com metadados.
    
    Args:
        hash_atual: Hash SHA256 dos documentos atuais
    """
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    
    metadados = {
        "hash": hash_atual,
        "data_criacao": datetime.now().isoformat(),
        "num_documentos": len(documentos),
        "chunk_size": CHUNK_SIZE,
        "chunk_overlap": CHUNK_OVERLAP
    }
    
    with open(FAISS_HASH_FILE, 'w', encoding='utf-8') as f:
        json.dump(metadados, f, indent=2, ensure_ascii=False)
    
    logger.info(f"Hash dos documentos salvo: {hash_atual[:16]}...")


def carregar_hash_documentos() -> Optional[dict]:
    """
    Carrega o hash salvo dos documentos.
    
    Returns:
        Dicionário com metadados ou None se arquivo não existe
    """
    if not FAISS_HASH_FILE.exists():
        return None
    
    try:
        with open(FAISS_HASH_FILE, 'r', encoding='utf-8') as f:
            return json.load(f)
    except (json.JSONDecodeError, IOError) as e:
        logger.warning(f"Erro ao carregar hash: {e}")
        return None


def verificar_faiss_existe() -> bool:
    """
    Verifica se os arquivos do índice FAISS existem no disco.
    
    Returns:
        True se ambos os arquivos existem
    """
    return FAISS_INDEX_FILE.exists() and FAISS_METADATA_FILE.exists()


def criar_novo_faiss(embeddings: HuggingFaceEmbeddings, chunks: list) -> FAISS:
    """
    Cria um novo índice FAISS e salva em disco.
    
    Args:
        embeddings: Modelo de embeddings configurado
        chunks: Lista de documentos chunkados
        
    Returns:
        Objeto FAISS indexado
    """
    logger.info("🔨 Criando novo índice FAISS...")
    
    vectorstore = FAISS.from_documents(
        documents=chunks,
        embedding=embeddings
    )
    
    # Salva em disco
    FAISS_INDEX_DIR.mkdir(parents=True, exist_ok=True)
    vectorstore.save_local(str(FAISS_INDEX_DIR))
    
    logger.info(f"✅ Índice FAISS criado e salvo em: {FAISS_INDEX_DIR}")
    logger.info(f"   - Documentos: {vectorstore.index.ntotal}")
    
    return vectorstore


def carregar_faiss_existente(embeddings: HuggingFaceEmbeddings) -> FAISS:
    """
    Carrega índice FAISS do disco.
    
    Args:
        embeddings: Modelo de embeddings configurado
        
    Returns:
        Objeto FAISS carregado
    """
    logger.info("💾 Carregando índice FAISS do disco...")
    
    vectorstore = FAISS.load_local(
        str(FAISS_INDEX_DIR),
        embeddings,
        allow_dangerous_deserialization=True  # Confiamos no nosso próprio arquivo
    )
    
    logger.info(f"✅ Índice FAISS carregado: {vectorstore.index.ntotal} vetores")
    
    return vectorstore


# =================================================================
# FUNÇÃO PARA INICIALIZAR O SISTEMA RAG
# =================================================================

@st.cache_resource
def inicializar_rag() -> Tuple[RetrievalQA, dict]:
    """
    Inicializa o sistema RAG com persistência inteligente em disco.
    Só recria o FAISS se os documentos mudaram ou índice não existe.
    
    Returns:
        Tupla com (qa_chain, info_status)
    """
    
    info_status = {
        "faiss_carregado_dispositivo": False,
        "faiss_recriado": False,
        "total_chunks": 0,
        "hash_documentos": ""
    }
    
    # 1. Divide documentos em chunks
    logger.info("📄 Processando documentos...")
    
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", "!", "?"]
    )
    
    chunks = text_splitter.create_documents(documentos)
    info_status["total_chunks"] = len(chunks)
    logger.info(f"   Total de chunks: {len(chunks)}")
    
    # 2. Inicializa embeddings
    logger.info("🧠 Carregando modelo de embeddings...")
    
    embeddings = HuggingFaceEmbeddings(
        model_name="sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2"
    )
    
    # 3. Verifica hash dos documentos para detectar mudanças
    hash_atual = calcular_hash_documentos(documentos)
    info_status["hash_documentos"] = hash_atual[:16]
    
    hash_salvo = carregar_hash_documentos()
    
    # 4. Decide se cria novo FAISS ou carrega existente
    if verificar_faiss_existe() and hash_salvo:
        if hash_salvo.get("hash") == hash_atual:
            # Documentos não mudaram, carrega do disco
            logger.info("📂 Documentos não alterados - carregando FAISS do disco")
            vectorstore = carregar_faiss_existente(embeddings)
            info_status["faiss_carregado_dispositivo"] = True
        else:
            # Documentos mudaram, recria índice
            logger.info("🔄 Documentos alterados - recriando FAISS")
            vectorstore = criar_novo_faiss(embeddings, chunks)
            salvar_hash_documentos(hash_atual)
            info_status["faiss_recriado"] = True
    else:
        # Primeira execução ou arquivos corrompidos
        logger.info("🆕 Primeira execução - criando novo FAISS")
        vectorstore = criar_novo_faiss(embeddings, chunks)
        salvar_hash_documentos(hash_atual)
        info_status["faiss_recriado"] = True
    
    # 5. Configura modelo LLM Groq
    logger.info("🤖 Configurando modelo Groq...")
    
    llm = ChatGroq(
        groq_api_key=GROQ_API_KEY,
        model="llama-3.3-70b-versatile",
        temperature=LLM_TEMPERATURE,
        max_tokens=LLM_MAX_TOKENS,
    )
    
    # 6. Prompt personalizado
    prompt_template = """
Você é um assistente de IA da Velocity Motors.

Sua função é ajudar clientes e concessionárias
sobre o RECALL 045 relacionado ao sistema
de frenagem eletrônica SFE v2.1.

REGRAS:
- Use APENAS as informações fornecidas.
- Não invente respostas.
- Caso não saiba, diga:
  "Não tenho essa informação nos documentos disponíveis."
- Seja claro, direto e empático.
- Responda sempre em português do Brasil.
- Formate a resposta de forma organizada e fácil de ler.

DOCUMENTOS:
{context}

PERGUNTA:
{question}

RESPOSTA:
"""
    
    prompt = PromptTemplate(
        template=prompt_template,
        input_variables=["context", "question"]
    )
    
    # 7. Configura retriever
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": RETRIEVER_K}
    )
    
    # 8. Constrói chain RAG
    logger.info("🔗 Construindo pipeline RAG...")
    
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        chain_type_kwargs={"prompt": prompt},
        return_source_documents=True
    )
    
    logger.info("✅ Pipeline RAG inicializada com sucesso!")
    
    return qa_chain, info_status


# =================================================================
# INTERFACE STREAMLIT
# =================================================================

def renderizar_sidebar(info_status: dict) -> None:
    """
    Renderiza a barra lateral com informações do sistema.
    
    Args:
        info_status: Dicionário com informações de status
    """
    
    with st.sidebar:
        st.image("https://img.icons8.com/color/96/000000/car--v1.png", width=80)
        st.markdown("## 📋 Informações")
        
        st.markdown("""
        **Recall 045**  
        Sistema de Frenagem Eletrônica SFE v2.1
        
        ---
        
        **Canais Oficiais:**
        - 📞 0800-123-VELOCITY
        - 🌐 www.velocity.com.br/recall-045
        - 📧 recall@velocity.com.br
        
        ---
        
        **Horário de Atendimento:**
        - Seg-Sex: 8h às 18h
        - Sáb: 8h às 12h
        """)
        
        st.markdown("---")
        
        # Status do sistema
        st.markdown("### 🔧 Status do Sistema")
        
        if info_status.get("faiss_carregado_dispositivo"):
            st.success("💾 FAISS carregado do disco")
        elif info_status.get("faiss_recriado"):
            st.info("🔄 FAISS recriado e salvo")
        
        st.metric("Chunks Indexados", info_status.get("total_chunks", 0))
        
        if info_status.get("hash_documentos"):
            st.caption(f"Hash docs: `{info_status['hash_documentos']}...`")
        
        st.markdown("---")
        
        # Botões de ação
        col1, col2 = st.columns(2)
        
        with col1:
            if st.button("🗑️ Limpar Chat", use_container_width=True):
                st.session_state.mensagens = [
                    {"role": "assistant", "content": "👋 Olá! Sou o assistente virtual da Velocity Motors. Como posso ajudá-lo com o Recall 045?"}
                ]
                st.rerun()
        
        with col2:
            if st.button("🔄 Resetar FAISS", use_container_width=True):
                # Remove arquivos do disco
                if FAISS_INDEX_DIR.exists():
                    import shutil
                    shutil.rmtree(FAISS_INDEX_DIR)
                # Limpa cache do Streamlit
                st.cache_resource.clear()
                st.rerun()
        
        st.markdown("---")
        st.markdown("💡 **Dica:** Clique nas perguntas sugeridas abaixo para testar!")


def main():
    """
    Interface principal do Streamlit.
    """
    
    # =============================================================
    # CABEÇALHO
    # =============================================================
    
    col1, col2, col3 = st.columns([1, 3, 1])
    
    with col2:
        st.title("🚗 Velocity Motors")
        st.markdown("### Assistente Virtual - Recall 045")
        st.markdown("---")
    
    # =============================================================
    # VERIFICAÇÃO DA API KEY
    # =============================================================
    
    if not GROQ_API_KEY:
        st.error("❌ **GROQ_API_KEY não encontrada!**")
        st.markdown("""
        **Como configurar:**
        1. Crie um arquivo `.env` na raiz do projeto
        2. Adicione: `GROQ_API_KEY="sua_chave_aqui"`
        3. Reinicie o Streamlit
        
        **Obter chave gratuita:** [console.groq.com](https://console.groq.com)
        """)
        st.stop()
    
    # =============================================================
    # INICIALIZA O SISTEMA RAG
    # =============================================================
    
    with st.spinner("🔄 Inicializando sistema RAG..."):
        try:
            qa_chain, info_status = inicializar_rag()
        except Exception as e:
            st.error(f"❌ Erro ao inicializar sistema RAG: {e}")
            st.markdown(f"```\n{e}\n```")
            st.stop()
    
    # =============================================================
    # RENDERIZA SIDEBAR
    # =============================================================
    
    renderizar_sidebar(info_status)
    
    # =============================================================
    # ÁREA DE CHAT
    # =============================================================
    
    # Inicializa histórico de mensagens
    if "mensagens" not in st.session_state:
        st.session_state.mensagens = [
            {"role": "assistant", "content": "👋 Olá! Sou o assistente virtual da Velocity Motors. Como posso ajudá-lo com o Recall 045?"}
        ]
    
    # Exibe mensagens do histórico
    for msg in st.session_state.mensagens:
        with st.chat_message(msg["role"]):
            st.markdown(msg["content"])
    
    # =============================================================
    # PERGUNTAS SUGERIDAS (BOTÕES)
    # =============================================================
    
    st.markdown("### 💬 Perguntas Frequentes:")
    
    cols = st.columns(3)
    for i, pergunta in enumerate(PERGUNTAS_SUGERIDAS):
        with cols[i % 3]:
            if st.button(pergunta, key=f"btn_{i}", use_container_width=True):
                # Adiciona a pergunta ao histórico
                st.session_state.mensagens.append({"role": "user", "content": pergunta})
                
                # Processa a pergunta
                with st.spinner("🤔 Processando..."):
                    try:
                        resultado = qa_chain.invoke({"query": pergunta})
                        resposta = resultado["result"]
                        
                        # Adiciona fontes se disponíveis
                        if resultado.get("source_documents"):
                            num_fontes = len(resultado["source_documents"])
                            resposta += f"\n\n---\n📚 *Baseado em {num_fontes} documento(s) interno(s)*"
                        
                        st.session_state.mensagens.append({"role": "assistant", "content": resposta})
                    except Exception as e:
                        logger.error(f"Erro ao processar pergunta: {e}")
                        st.session_state.mensagens.append({
                            "role": "assistant", 
                            "content": f"❌ Erro ao processar. Por favor, tente novamente.\n\n*Detalhes técnicos: {str(e)}*"
                        })
                
                st.rerun()
    
    st.markdown("---")
    
    # =============================================================
    # INPUT DE CHAT LIVRE
    # =============================================================
    
    if pergunta_usuario := st.chat_input("Digite sua pergunta sobre o recall..."):
        # Adiciona pergunta ao histórico
        st.session_state.mensagens.append({"role": "user", "content": pergunta_usuario})
        
        # Processa a pergunta
        with st.spinner("🤔 Processando sua pergunta..."):
            try:
                resultado = qa_chain.invoke({"query": pergunta_usuario})
                resposta = resultado["result"]
                
                # Adiciona informação sobre fontes
                if resultado.get("source_documents"):
                    num_fontes = len(resultado["source_documents"])
                    resposta += f"\n\n---\n📚 *Resposta baseada em {num_fontes} documento(s) interno(s)*"
                
                st.session_state.mensagens.append({"role": "assistant", "content": resposta})
            except Exception as e:
                logger.error(f"Erro no chat: {e}")
                st.session_state.mensagens.append({
                    "role": "assistant", 
                    "content": f"❌ Desculpe, ocorreu um erro. Por favor, tente novamente.\n\n*Detalhes: {str(e)}*"
                })
        
        st.rerun()
    
    # =============================================================
    # RODAPÉ
    # =============================================================
    
    st.markdown("---")
    st.markdown(
        "<center><small>Velocity Motors © 2024 | Recall 045 | Sistema RAG com Groq | FAISS Persistente v2.0</small></center>", 
        unsafe_allow_html=True
    )

# =================================================================
# EXECUÇÃO
# =================================================================

if __name__ == "__main__":
    main()