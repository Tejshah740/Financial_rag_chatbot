from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings,HuggingFacePipeline
from langchain_community.vectorstores import FAISS 
from transformers import pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_core.runnables import RunnableParallel,RunnableLambda,RunnablePassthrough
from data.loader import load_text



#splitter
splitter=RecursiveCharacterTextSplitter(chunk_size=500,chunk_overlap=100)
raw_text=load_text()
chunks=splitter.create_documents([raw_text])

#embeddings
embeddings=HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

#vector store
vector_store=FAISS.from_documents(chunks,embeddings)

#retriever
retriever=vector_store.as_retriever(search_type='mmr',search_kwargs={'k':3})

#prompt
prompt = PromptTemplate(
    input_variables=["context", "question"],
    template="""
You are a retrieval-based financial assistant.

RULES (follow strictly):
- Use ONLY the information explicitly present in the context.
- Do NOT add general financial knowledge.
- Do NOT speculate or give opinions.
- If the context does not fully answer the question, answer ONLY with the parts that are present.
- If the context contains no relevant information, reply exactly:
  "Not found in the provided documents."

Context:
{context}

Question:
{question}

Answer:
"""
)

#model
pipe=pipeline(
    "text-generation",
    model='Qwen/Qwen2.5-1.5B-Instruct',
    temperature=0.2
)
model=HuggingFacePipeline(pipeline=pipe)

#context_gen
def build_context(docs):
    context_text="\n\n".join(doc.page_content for doc in docs)
    return context_text

#parser
parser=StrOutputParser()

#chain
parralel_chain=RunnableParallel({
    'context':retriever|RunnableLambda(build_context),
    'question':RunnablePassthrough()
})
chain=parralel_chain|prompt|model|parser
__all__ = ["chain"]