import threading
import logging
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings, HuggingFacePipeline
from langchain_community.vectorstores import FAISS 
from transformers import pipeline
from langchain_core.prompts import PromptTemplate
from langchain_core.output_parsers import StrOutputParser
from data.loader import load_documents

# Setup logging
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s [%(levelname)s] %(name)s: %(message)s"
)
logger = logging.getLogger("RAGSystem")

class RAGSystem:
    def __init__(self):
        self.initialized = False
        self.error_message = None
        self.status = "idle"  # Possible states: idle, initializing, ready, error
        self.retriever = None
        self.llm_chain = None
        self._lock = threading.Lock()
        self._thread = None

    def start_initialization(self):
        """Launches the initialization process in a background thread."""
        with self._lock:
            if self.status in ["initializing", "ready"]:
                logger.info(f"RAGSystem: Initialization already in progress or completed (status: {self.status})")
                return
            self.status = "initializing"
            self._thread = threading.Thread(target=self._initialize, daemon=True)
            self._thread.start()
            logger.info("RAGSystem: Background initialization thread started.")

    def _initialize(self):
        """Asynchronously loads the document, builds FAISS vectors, and loads the LLM."""
        try:
            # 1. Load pages from PDF
            logger.info("RAGSystem: Loading PDF document...")
            docs = load_documents()
            logger.info(f"RAGSystem: Loaded {len(docs)} pages successfully.")

            # 2. Text Splitting
            logger.info("RAGSystem: Splitting documents into chunks...")
            splitter = RecursiveCharacterTextSplitter(chunk_size=500, chunk_overlap=100)
            chunks = splitter.split_documents(docs)
            logger.info(f"RAGSystem: Created {len(chunks)} chunks.")

            # 3. Load Embeddings
            logger.info("RAGSystem: Instantiating HuggingFace Embeddings (all-MiniLM-L6-v2)...")
            embeddings = HuggingFaceEmbeddings(model_name='sentence-transformers/all-MiniLM-L6-v2')

            # 4. Create Vector Store and Retriever
            logger.info("RAGSystem: Constructing FAISS vector index...")
            vector_store = FAISS.from_documents(chunks, embeddings)
            self.retriever = vector_store.as_retriever(search_type='mmr', search_kwargs={'k': 3})
            logger.info("RAGSystem: Vector store retrieval configured.")

            # 5. Define prompt
            prompt = PromptTemplate(
                input_variables=["context", "question"],
                template="""You are a retrieval-based financial assistant.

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

            # 6. Load Local LLM Pipeline (Qwen 1.5B Instruct)
            logger.info("RAGSystem: Loading HuggingFace pipeline (Qwen/Qwen2.5-1.5B-Instruct)...")
            pipe = pipeline(
                "text-generation",
                model='Qwen/Qwen2.5-1.5B-Instruct',
                temperature=0.2,
                max_new_tokens=512,
                return_full_text=False
            )
            model = HuggingFacePipeline(pipeline=pipe)
            logger.info("RAGSystem: Local model loaded successfully.")

            # 7. Construct LLM Chain
            parser = StrOutputParser()
            self.llm_chain = prompt | model | parser

            with self._lock:
                self.status = "ready"
                self.initialized = True
            logger.info("RAGSystem: Successfully initialized all components. RAG is active.")

        except Exception as e:
            logger.exception("RAGSystem: Initialization failed due to error.")
            with self._lock:
                self.status = "error"
                self.error_message = str(e)

    def is_ready(self) -> bool:
        with self._lock:
            return self.initialized

    def query(self, question: str):
        """Runs the RAG question-answering pipeline."""
        if not self.is_ready():
            raise RuntimeError(f"RAG system is not ready. Current status: {self.status}. Error: {self.error_message}")

        # Retrieve matching chunks
        logger.info(f"RAGSystem: Retrieving chunks for question: {question}")
        docs = self.retriever.invoke(question)

        # Build context prompt
        context_parts = []
        for i, doc in enumerate(docs):
            page_num = doc.metadata.get("page", "N/A")
            context_parts.append(f"[Source {i+1}: Page {page_num}]\n{doc.page_content}")
        context_text = "\n\n".join(context_parts)

        # Run model generation
        logger.info("RAGSystem: Generating answer from local model...")
        answer = self.llm_chain.invoke({"context": context_text, "question": question})

        # Format retrieved source chunks for the frontend
        sources = [
            {
                "id": idx + 1,
                "page": doc.metadata.get("page", "N/A"),
                "content": doc.page_content
            }
            for idx, doc in enumerate(docs)
        ]

        return {
            "answer": answer.strip(),
            "sources": sources
        }

# Global system instance
rag_system = RAGSystem()