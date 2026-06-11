import os
from langchain_community.vectorstores import FAISS
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langchain_core.runnables import RunnablePassthrough, RunnableLambda
from langchain_core.output_parsers import StrOutputParser
from dotenv import load_dotenv

load_dotenv()

def get_embeddings():
    return HuggingFaceEmbeddings(
        model_name="sentence-transformers/all-MiniLM-L6-v2",
        model_kwargs={"device": "cpu"}
    )

def build_vectorstore(documents: list):
    print("Building vectorstore...")
    embeddings = get_embeddings()
    vectorstore = FAISS.from_documents(documents, embeddings)
    vectorstore.save_local("vectorstore/farming_index")
    print("Vectorstore saved!")
    return vectorstore

def load_vectorstore():
    embeddings = get_embeddings()
    return FAISS.load_local(
        "vectorstore/farming_index",
        embeddings,
        allow_dangerous_deserialization=True
    )

def get_llm():
    api_key = os.getenv("GROQ_API_KEY")
    if not api_key:
        raise ValueError("GROQ_API_KEY not found!")
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.2,
        api_key=api_key
    )

def get_rag_chain(vectorstore):
    llm = get_llm()
    retriever = vectorstore.as_retriever(
        search_type="similarity",
        search_kwargs={"k": 4}
    )

    qa_prompt = ChatPromptTemplate.from_messages([
        ("system",
         """You are an expert farming and agriculture assistant.
Answer the farmer's question using ONLY the information from the provided context.
If the context does not contain enough info, say so honestly.

Context:
{context}"""),
        ("human", "{input}")
    ])

    def retrieve_and_format(inputs):
        question = inputs["input"]
        docs = retriever.invoke(question)
        context = "\n\n".join(doc.page_content for doc in docs)
        return {"context": context, "input": question, "docs": docs}

    def build_response(inputs):
        prompt_inputs = {"context": inputs["context"], "input": inputs["input"]}
        answer = (qa_prompt | llm | StrOutputParser()).invoke(prompt_inputs)
        return {"answer": answer, "context": inputs["docs"]}

    chain = RunnableLambda(retrieve_and_format) | RunnableLambda(build_response)
    return chain
