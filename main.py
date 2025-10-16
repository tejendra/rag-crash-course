import os
import shutil
from langchain_core.documents import Document
from langchain_community.document_loaders import TextLoader
from langchain_community.document_loaders import DirectoryLoader
from langchain_community.document_loaders import PyMuPDFLoader, PyPDFLoader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from pathlib import Path
import numpy as np
from sentence_transformers import SentenceTransformer
import chromadb
from chromadb.config import Settings
import uuid
from typing import List, Dict, Any, Tuple
from sklearn.metrics.pairwise import cosine_similarity
from langchain_groq import ChatGroq
from dotenv import load_dotenv

load_dotenv()

GROQ_API_KEY = os.getenv("GROQ_API_KEY")
llm = ChatGroq(groq_api_key=GROQ_API_KEY, model_name="llama-3.1-8b-instant", temperature=0.1, max_tokens=1024)


def demo_text_document():
    loader = TextLoader("./data/text_files/python_intro.txt", encoding="utf-8")
    document = loader.load()
    print(f"Single text file: \n\n {document}\n\n")

def demo_txt_directory():
    directoryLoader = DirectoryLoader(
        "./data/text_files", 
        glob="**/*.txt",
        loader_cls=TextLoader,
        loader_kwargs={'encoding': 'utf-8'},
        show_progress=False
    )
    textDocuments = directoryLoader.load()
    print("Text Documents: ")
    print(textDocuments)
    print()

def demo_pdf_directory():
    pdfDirectoryLoader = DirectoryLoader(
        "./data/pdf", 
        glob="**/*.pdf",
        loader_cls=PyMuPDFLoader,
        show_progress=False
    )
    pdfDocuments = pdfDirectoryLoader.load()
    print("PDF Documents: ")
    print(pdfDocuments)
    print()

class EmbeddingManager:
    """Handles document embedding generation using SentenceTransformer"""

    def __init__(self, model_name: str = "all-MiniLM-L6-v2"):
        """
        Initialize the embedding manager

        Args:
            model_name: HuggingFace model name for sentence embeddings
        """
        self.model_name = model_name
        self.model = None
        self._load_model()
    
    def _load_model(self):
        """Load the SentenceTransfomer model"""

        try:
            print(f"Loading embedding model: {self.model_name}")
            self.model = SentenceTransformer(self.model_name)
            print(f"Model loaded successfully. Embedding dimension: {self.model.get_sentence_embedding_dimension()}")
        except Exception as e:
            print(f"Error loading model {self.model_name}: {e}")
            raise
    
    def generate_embeddings(self, texts: List[str]) -> np.ndarray:
        """
        Generate embeddings for a list of tests
        
        Args:
            texts: List of text strings to embed
        
        Returns
            numpy array of embeddings with shape (len(texts, embedding_dim))
        """
        if not self.model:
            raise ValueError("Model not loaded")
        
        print(f"Generating embeddings for {len(texts)} texts...")
        embeddings = self.model.encode(texts, show_progress_bar=True)
        print(f"Generated embeddings with shape: {embeddings.shape}")
        return embeddings

class VectorStore:
    """Manges document embeddings in a ChromaDB vector store"""

    def __init__(self, collection_name: str = "pdf_documents", persist_directory: str = "./data/vector_store"):
        """
        Initialize the vector store

        Args:
            collection_name: Name of the ChromaDB collection
            persist_directory: Directory to persist the vector store
        """

        self.collection_name = collection_name
        self.persist_directory = persist_directory
        self.client = None
        self.collection = None
        self._initialize_store()
    
    def _initialize_store(self):
        """Initialize ChromaDB client and collection"""

        try:
            # Uncomment the next two lines if you need to create persistent ChromaDB client
            # os.makedirs(self.persist_directory, exist_ok=True)
            # self.client = chromadb.PersistentClient(path=self.persist_directory)
            self.client = chromadb.EphemeralClient()

            # Get or create collection
            self.collection = self.client.get_or_create_collection(
                name=self.collection_name,
                metadata={"description": "PDF document embeddings for RAG"}
            )

            print(f"Vector store initialized for collection {self.collection_name}")
            print(f"Existing documents in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error initializing vector store: {e}")
    
    def add_documents(self, documents: List[Any], embeddings: np.ndarray):
        """
        Add documents and their embeddings to the vector store

        Args:
            documents: List of LangChain Documents
            embeddings: Corresponding embeddings for the documents
        """

        if len(documents) != len(embeddings):
            raise ValueError("Number of documents must match number of embeddings")
        
        print(f"Adding {len(documents)} documents to the vector store")

        # Prepare data for ChromaDB
        ids = []
        metadatas = []
        document_text = []
        embeddings_list = []

        for i, (doc, embedding) in enumerate(zip(documents, embeddings)):
            doc_id = f"doc_{uuid.uuid4().hex[:8]}_{i}"
            ids.append(doc_id)
            metadata = dict(doc.metadata)
            metadata['doc_index'] = i
            metadata['content_length'] = len(doc.page_content)
            metadatas.append(metadata)

            document_text.append(doc.page_content)

            embeddings_list.append(embedding.tolist())
    
        try:
            self.collection.add(
                ids=ids,
                embeddings=embeddings_list,
                metadatas=metadatas,
                documents=document_text
            )

            print(f"Added {len(documents)} documents to vector store")
            print(f"Total documents in collection: {self.collection.count()}")
        except Exception as e:
            print(f"Error adding documents to vector store: {e}")
            raise

class RAGRetriever:
    """Handles query-based retrieval from the vector store"""

    def __init__(self, vector_store: VectorStore, embedding_manager: EmbeddingManager):
        """
        Initialize the retriever

        Args:
            vector_store: Vector store containing document embeddings
            embedding_manager: Manager for generating query embeddings
        """
        
        self.vector_store = vector_store
        self.embedding_manager = embedding_manager

    def retrieve(self, query: str, top_k: int = 5, score_threshold: float = 0.0) -> List[Dict[str, Any]]:
        """
        Retrieve relevant documents for a query

        Args:
            query: the search query
            top_k: Number of top results to return
            score_threshold: Minimum similarity score threshold

        Returns:
            List of dictionaries containing retrieved documents and metadata
        """

        print(f"Retrieving documents for query: '{query}'")

        # Generate query embeddings
        query_embedding = self.embedding_manager.generate_embeddings([query])[0]

        # Search in the vector store
        try:
            results = self.vector_store.collection.query(
                query_embeddings=[query_embedding.tolist()],
                n_results=top_k
            )

            retrieved_docs = []

            if results['documents'] and results['documents'][0]:
                documents = results['documents'][0]
                metadatas = results["metadatas"][0]
                distances = results["distances"][0]
                ids = results["ids"][0]

                for i, (doc_id, document, metadata, distance) in enumerate(zip(ids, documents, metadatas, distances)):
                    # Convert distance to similarity score
                    similarity_score = 1 - distance

                    if similarity_score >= score_threshold:
                        retrieved_docs.append({
                            'id': doc_id,
                            'content': document,
                            'metadata': metadata,
                            'similarity_score': similarity_score,
                            'distance': distance,
                            'rank': i+1
                        })
                print(f"Retrieved {len(retrieved_docs)} documents after filtering")
            else:
                print("No documents found")
            
            return retrieved_docs
        
        except Exception as e:
            print(f"Error during retrieval: {e}")
            return []

class UploadPDF:
    """Given a file path, uploads all the PDFs in that file/directory. Then will Document then create Chunks and Embeddings and upload to Vector Store"""

    def __init__(self, file_path: str = ""):
        """
        Initialize UploadPDF

        Args:
            file_path: File path to single PDF file or directory that contains PDF files
        """     
        if not file_path:
            raise ValueError("Invalid file path")
        
        self.file_path = file_path
        self.all_documents = []
        self.chunks: list[Document] = []
        self.pdf_text: list[str] = []
        self.embedding_manager = EmbeddingManager()
        self.embeddings = None
        self.vector_store = VectorStore()

        self.__upload_pdfs__()

    def __upload_pdfs__(self):
        self.__process_all_pdfs__()
        self.__split_documents__()
        self.__create_embeddings__()
        self.__save_embeddings_to_vector_store__()

    def __process_all_pdfs__(self):
        """ Step 1: Process all PDF files into Documents"""

        pdf_directory = Path(self.file_path)

        pdf_list = list(pdf_directory.glob("**/*.pdf"))

        print(f"Found {len(pdf_list)} PDF files to process")

        for pdf_file in pdf_list:
            print(f"Processing: {pdf_file.name}")

            try:
                loader = PyPDFLoader(str(pdf_file))
                documents = loader.load()

                for doc in documents:
                    doc.metadata['source_file'] = pdf_file.name
                    doc.metadata['file_type'] = 'pdf'
                
                self.all_documents.extend(documents)

                print(f"Loaded {len(documents)} pages")

            except Exception as e:
                print(f"Error: {e}")
                raise e
    
    def __split_documents__(self, chunk_size = 1000, chunk_overlap = 200):
        """Step 2: Split and create Chunk of the PDF Documents"""

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )

        split_docs = text_splitter.split_documents(self.all_documents)
        print(f"Split {len(self.all_documents)} documents into {len(split_docs)} chunks")

        for split_doc in split_docs:
            self.chunks.append(split_doc)
            self.pdf_text.append(split_doc.page_content)

    def __create_embeddings__(self):
        """Step 3: Create Embeddings (vectors) for each chunk"""
        self.embeddings = self.embedding_manager.generate_embeddings(self.pdf_text)
    
    def __save_embeddings_to_vector_store__(self):
        """Step 4: Store embeddings in the vector store"""
        self.vector_store.add_documents(self.chunks, self.embeddings)

def ask_gpt(rag_retriever: RAGRetriever):
    while True:
        query = input("Ask me anything (or type in 'q' or 'quit' to exit): ")
        if query.lower() == 'q' or query.lower() == 'quit':
            break
        else:
            # Step 6: Retrieve relevant documents that match the query
            results = rag_retriever.retrieve(query)
            resultsContent = "\n\n".join([doc['content'] for doc in results]) if results else ""

             # Step 7: Add the documents as context and the user query and pass it to the LLM for a response
            prompt = f"""Using only the following context, answer the question concisely. If the context does not contain the answer to the query, return 'I don't have that answer in my context' but do not use your intelligence to answer the question.
            Context:
            {resultsContent}

            Question: {query}
            """

            response = llm.invoke([prompt])
            answer = response.content

            print(answer)
            print()

def main():
    # Step 1: Process the PDF files
    # Step 2: Create small chunks for each file/page
    # Step 3: Create embeddings from the chunks
    # Step 4: Save the embeddings to vector store
    upload_pdf_manager = UploadPDF(file_path="./data/pdf")
    
    # Step 5: Initialize RAG Retrieve to use the uploaded documents to answer queries
    rag_retriever = RAGRetriever(upload_pdf_manager.vector_store, upload_pdf_manager.embedding_manager)

    # Step 6: Using the user query, retreive relevant documents
    # Step 7: Build a prompt using the documents as context and the user query and pass it to LLM to give back the response
    ask_gpt(rag_retriever)

    # query="What are the 4 designated categories for the use of AI Systems?"
    # query="What is a foundational model?"
    # query="Where is empire state building?"
    # query="What are the currency used in Portugal?"
   
if __name__ == "__main__":
    main()
