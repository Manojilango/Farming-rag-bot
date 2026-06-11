# 🌾 Farming Knowledge Bot — RAG Pipeline

An AI-powered Q&A application built using Retrieval-Augmented Generation (RAG).

## 🔧 Tech Stack
- **FAISS** — Vector store for document retrieval
- **Groq LLM** — Language model for answer generation
- **LangChain** — RAG pipeline framework
- **HuggingFace** — Text embeddings
- **Streamlit** — Frontend UI

## 🚀 How It Works
1. Upload any farming PDF document
2. FAISS indexes and stores document chunks as vectors
3. User asks a question
4. FAISS retrieves top 4 most relevant chunks
5. Groq LLM answers based ONLY on retrieved context
6. System prompt engineered to prevent hallucination

## 💡 Prompt Engineering
- Engineered system prompts to constrain LLM to retrieved context only
- Tested zero-shot, few-shot, and chain-of-thought prompting techniques
- Used low temperature (0.2) for factual, consistent answers

## 📦 Setup
pip install -r requirements.txt
echo "GROQ_API_KEY=your_key_here" > .env
streamlit run app.py
