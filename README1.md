# 🚗 Velocity Motors - Assistente Virtual RAG (Recall 045)

Assistente de IA para atendimento sobre o **Recall 045** do sistema de frenagem eletrônica SFE v2.1.

## ⚡ Stack

| Tecnologia | Uso |
|-----------|-----|
| **Streamlit** | Interface web |
| **Groq API** | LLM (Llama 3.1) |
| **HuggingFace** | Embeddings gratuitos |
| **FAISS** | Busca vetorial |
| **LangChain** | Pipeline RAG |

## 🚀 Instalação

```bash
# 1. Clone o repositório
git clone https://github.com/seu-usuario/velocity-rag-recall045.git
cd velocity-rag-recall045

# 2. Crie o ambiente virtual
python -m venv venv
venv\Scripts\activate  # Windows
source venv/bin/activate  # Linux/Mac

# 3. Instale as dependências
pip install -r requirements.txt

# 4. Configure a API Key
cp .env.example .env
# Edite .env e adicione sua GROQ_API_KEY
```

## 🔑 Obter API Key Gratuita

1. Acesse [console.groq.com](https://console.groq.com)
2. Crie uma conta gratuita
3. Gere uma API Key em **API Keys**
4. Cole no arquivo `.env`

## ▶️ Executar

```bash
streamlit run rag_chatbot_streamlit.py
```

O navegador abrirá em `http://localhost:8501`

## 📋 Funcionalidades

- 💬 **Chat interativo** com histórico de conversa
- 🧪 **Testes automáticos** com perguntas-chave
- 📚 **Respostas baseadas em documentos** (RAG)
- 💾 **Persistência do índice FAISS** em disco
- 🔄 **Detecção automática** de mudanças nos documentos

## 📁 Estrutura

```
├── rag_chatbot_streamlit.py   # Aplicação principal
├── requirements.txt           # Dependências
├── .env.example             # Template de configuração
├── .env                     # Configuração local (não commitar!)
├── faiss_index/             # Índice vetorial persistido
└── README.md                # Este arquivo
```

## ⚠️ Atenção

- Nunca commitar o arquivo `.env` (contém chave API)
- O índice FAISS é criado automaticamente na primeira execução
- Requer conexão com internet para API Groq

## 👥 Grupo

**Grupo 2 - Montadora de Veículos**  
Projeto acadêmico de Sistemas de IA

---

🔒 Velocity Motors © 2026 | Recall 045 | Sistema RAG com Groq
