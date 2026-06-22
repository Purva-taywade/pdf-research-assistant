import os

from langchain_community.document_loaders import PyPDFLoader
from langchain_community.vectorstores import FAISS
from langchain_text_splitters import CharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_classic.chains.question_answering import load_qa_chain
from transformers import pipeline
from langchain_huggingface import HuggingFacePipeline



# Load PDF
pdf_path = "sample.pdf"
loader = PyPDFLoader(pdf_path)
documents = loader.load()

# Split into chunks
text_splitter = CharacterTextSplitter(
    chunk_size=1000,
    chunk_overlap=200
)
docs = text_splitter.split_documents(documents)

# Create embeddings and vector DB
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
db = FAISS.from_documents(docs, embeddings)

# Ask question
query = input("Ask something about the PDF: ")

# Retrieve relevant chunks
relevant_docs = db.similarity_search(query)

pipe = pipeline(
    "text-generation",
    model="google/flan-t5-base"
)

llm = HuggingFacePipeline(pipeline=pipe)

# QA chain
chain = load_qa_chain(llm, chain_type="stuff")

response = chain.run(
    input_documents=relevant_docs,
    question=query
)

print("\nAnswer:")
print(response)