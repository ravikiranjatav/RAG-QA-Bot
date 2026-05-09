from langchain_ibm import WatsonxLLM
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.vectorstores import Chroma
from langchain_community.document_loaders import PyPDFLoader
from langchain.chains import RetrievalQA
from langchain_community.embeddings import FakeEmbeddings

import gradio as gr
import warnings

warnings.filterwarnings("ignore")


## LLM (still watsonx via langchain_ibm)
def get_llm():
    model_id = "ibm/granite-3-2-8b-instruct"

    # Minimal params; your environment credentials are configured by the lab
    parameters = {
        "decoding_method": "sample",
        "max_new_tokens": 256,
        "temperature": 0.5,
    }

    watsonx_llm = WatsonxLLM(
        model_id=model_id,
        url="https://us-south.ml.cloud.ibm.com",
        project_id="skills-network",
        params=parameters,
    )
    return watsonx_llm


## Document loader
def document_loader(file_path: str):
    loader = PyPDFLoader(file_path)
    loaded_document = loader.load()
    return loaded_document


## Text splitter
def text_splitter(data):
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
    )
    chunks = splitter.split_documents(data)
    return chunks


## Embedding model (FakeEmbeddings for stability in this lab env)
def local_embedding():
    # FakeEmbeddings generates deterministic vectors without external API calls
    return FakeEmbeddings(size=768)


## Vector database
def vector_database(chunks):
    embedding_model = local_embedding()
    vectordb = Chroma.from_documents(
        documents=chunks,
        embedding=embedding_model,
    )
    return vectordb


## Retriever
def retriever(file_path: str):
    documents = document_loader(file_path)
    chunks = text_splitter(documents)
    vectordb = vector_database(chunks)
    retr = vectordb.as_retriever()
    return retr


## QA Chain
def retriever_qa(file_path, query):
    llm = get_llm()
    retr_obj = retriever(file_path)

    qa = RetrievalQA.from_chain_type(
        llm=llm,
        retriever=retr_obj,
        chain_type="stuff",
    )

    response = qa.invoke({"query": query})
    return response["result"]


## Gradio App
rag_application = gr.Interface(
    fn=retriever_qa,
    inputs=[
        gr.File(
            label="Upload PDF",
            file_types=[".pdf"],
            type="filepath",
        ),
        gr.Textbox(label="Ask Question"),
    ],
    outputs=gr.Textbox(label="Answer"),
    title="RAG QA Bot",
    description="Upload PDF and ask questions.",
    flagging_mode="never",
)


rag_application.launch(
    server_name="0.0.0.0",
    server_port=7860,
)