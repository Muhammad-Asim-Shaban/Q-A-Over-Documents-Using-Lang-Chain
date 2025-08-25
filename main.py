from dotenv import load_dotenv
import streamlit as st
import tempfile
from langchain_community.document_loaders import PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import FAISS
from langchain_huggingface import ChatHuggingFace,HuggingFaceEndpoint,HuggingFaceEmbeddings,HuggingFaceEndpointEmbeddings
from langchain.chains.retrieval_qa.base import RetrievalQA

st.title("Document QA System")
file=st.file_uploader("Upload a PDF file", type=["pdf"])
if file is not None:
    with tempfile.NamedTemporaryFile(delete=False, suffix=".pdf") as tmp_file:
        tmp_file.write(file.read())
        tmp_file_path = tmp_file.name
    loader=PyPDFLoader(tmp_file_path)

    docs=loader.load()

    embeddings=HuggingFaceEndpointEmbeddings(repo_id='sentence-transformers/all-MiniLM-L6-v2')

    splitter=RecursiveCharacterTextSplitter(chunk_size=1000,chunk_overlap=200)

    chunks=splitter.split_documents(docs)

    vector_store=FAISS.from_documents(chunks,embeddings)

    llm=HuggingFaceEndpoint(repo_id="google/gemma-2-2b-it", task="text-generation")
    model=ChatHuggingFace(llm=llm)

    qa_chain = RetrievalQA.from_chain_type(
        llm=model,
        retriever=vector_store.as_retriever(),
        return_source_documents=True
    )


    query=st.text_input(label='Write the question')
    if query:
        answer = qa_chain.invoke({"query": query})
        st.write("Answer:")
        st.write(answer['result'])
