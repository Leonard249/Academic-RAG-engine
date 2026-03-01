import os
import streamlit as st
from langchain_community.document_loaders import DirectoryLoader, PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_chroma import Chroma
from langchain_ollama import ChatOllama, OllamaEmbeddings
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnablePassthrough
from langchain_core.output_parsers import StrOutputParser

NOTES_FOLDER_PATH = "./notes" 

st.set_page_config(page_title="My Notes Study Bot", page_icon="📚")
st.title("📚 My Notes Study Bot")
st.markdown("Powered by **Ollama**, **ChromaDB**, and your local PDFs.")

if "messages" not in st.session_state:
    st.session_state.messages = []

@st.cache_resource
def setup_rag_chain():
    with st.spinner(f"Loading PDFs from {NOTES_FOLDER_PATH}..."):
        loader = DirectoryLoader(
            NOTES_FOLDER_PATH, 
            glob="**/*.pdf", 
            loader_cls=PyPDFLoader
        )
        raw_documents = loader.load()
        
        if not raw_documents:
            st.error("No PDFs found! Please check the NOTES_FOLDER_PATH.")
            st.stop()

    # Split the documents
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000, 
        chunk_overlap=200 
    )
    chunks = text_splitter.split_documents(raw_documents)
    for chunk in chunks:
        # Extract the file path 
        source = chunk.metadata.get("source", "Unknown file")
        
        # Prepend it directly to the text so the Vector DB "reads" the folder name!
        chunk.page_content = f"[Source Path: {source}]\n\n{chunk.page_content}"

    # Embed and Store
    embeddings = OllamaEmbeddings(model="nomic-embed-text")
    
    # We create a new directory for this updated database
    vectorstore = Chroma.from_documents(
        documents=chunks, 
        embedding=embeddings,
        persist_directory="./chroma_db_notes_v2" 
    )
    
    retriever = vectorstore.as_retriever(search_kwargs={"k": 10})

    # Define the Prompt
    template = """You are a helpful study assistant. Answer the question based ONLY on the following context from the student's notes. 
    The context includes the file path where the notes were found, which indicates the module (e.g., SC1003).
    
    Context: {context}
    
    Question: {question}
    
    Answer in a clear, structured way. If you use information from the context, mention which file it came from.
    """
    prompt = ChatPromptTemplate.from_template(template)

    model = ChatOllama(model="llama3")

    chain = (
        {"context": retriever, "question": RunnablePassthrough()}
        | prompt
        | model
        | StrOutputParser()
    )
    
    return chain

# Load the RAG chain 
rag_chain = setup_rag_chain()

# UI
for message in st.session_state.messages:
    with st.chat_message(message["role"]):
        st.markdown(message["content"])

if prompt := st.chat_input("Ask a question about your modules (e.g., 'What is covered in SC1003?')..."):
    st.chat_message("user").markdown(prompt)
    st.session_state.messages.append({"role": "user", "content": prompt})

    with st.chat_message("assistant"):
        with st.spinner("Searching your notes and thinking..."):
            response = rag_chain.invoke(prompt)
            st.markdown(response)
            
    st.session_state.messages.append({"role": "assistant", "content": response})