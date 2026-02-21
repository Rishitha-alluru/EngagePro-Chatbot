import os
import numpy as np
from typing import List, Dict, Tuple
import re

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import hf_embeddings


class CleanRAGSystem:
    """Clean RAG system for concise responses"""
    
    def __init__(self, pdf_path: str = "data/Company_Brochure.pdf"):
        self.pdf_path = pdf_path
        self.chunks = []
        self.embeddings = []
        
    def load_pdf(self):
        """Load and clean PDF content"""
        if not os.path.exists(self.pdf_path):
            raise FileNotFoundError(f"PDF not found: {self.pdf_path}")
        
        reader = PdfReader(self.pdf_path)
        all_text = []
        
        # Extract and clean text
        for page in reader.pages:
            text = page.extract_text()
            if text:
                # Clean the text
                text = re.sub(r'===== Page \d+ =====', '', text)
                text = re.sub(r'\s+', ' ', text).strip()
                all_text.append(text)
        
        full_text = ' '.join(all_text)
        
        # Split into meaningful chunks
        splitter = RecursiveCharacterTextSplitter(
            chunk_size=500,
            chunk_overlap=50,
            separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""]
        )
        
        self.chunks = splitter.split_text(full_text)
        
        # Create embeddings
        self.embeddings = [hf_embeddings.encode(chunk) for chunk in self.chunks]
        
        print(f"✓ Loaded {len(self.chunks)} clean chunks")
    
    def get_context(self, query: str) -> Dict:
        """Get concise context for query"""
        if not self.chunks:
            self.load_pdf()
        
        # Encode query
        query_embedding = hf_embeddings.encode(query)
        
        # Find most relevant chunks
        similarities = []
        for chunk_embedding in self.embeddings:
            similarity = np.dot(query_embedding, chunk_embedding) / (
                np.linalg.norm(query_embedding) * np.linalg.norm(chunk_embedding)
            )
            similarities.append(similarity)
        
        # Get top 2 chunks
        top_indices = np.argsort(similarities)[-2:][::-1]
        
        context_parts = []
        sources = []
        
        for idx in top_indices:
            if similarities[idx] > 0.1:
                context_parts.append(self.chunks[idx])
                sources.append(f"Company document (relevance: {similarities[idx]:.2f})")
        
        context = "\n\n".join(context_parts)[:800]  # Limit context length
        
        return {
            "context": context,
            "sources": sources,
            "confidence": float(np.mean([similarities[i] for i in top_indices])) if top_indices.size > 0 else 0.0
        }


# Singleton
_rag_instance = None

def get_rag_system():
    global _rag_instance
    if _rag_instance is None:
        _rag_instance = CleanRAGSystem()
    return _rag_instance