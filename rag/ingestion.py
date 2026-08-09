"""
Document ingestion module for loading and processing documents.
"""
import os
import logging
from typing import List, Dict, Any
from pathlib import Path

from pypdf import PdfReader
from langchain_text_splitters import RecursiveCharacterTextSplitter

from utils.helpers import generate_chunk_id
from utils.error_handler import DocumentIngestionError, handle_errors

logger = logging.getLogger(__name__)

class DocumentIngestion:
    """Handles document loading and chunking."""
    
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50):
        """
        Initialize the document ingestion pipeline.
        
        Args:
            chunk_size: Size of each text chunk
            chunk_overlap: Overlap between chunks
        """
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=chunk_size,
            chunk_overlap=chunk_overlap,
            separators=["\n\n", "\n", ". ", " ", ""],
            length_function=len,
        )
        logger.info(f"Initialized DocumentIngestion with chunk_size={chunk_size}")
    
    @handle_errors
    def load_document(self, file_path: str) -> List[Dict[str, Any]]:
        """
        Load and chunk a document.
        
        Args:
            file_path: Path to the document
            
        Returns:
            List of chunks with metadata
        """
        file_path = Path(file_path)
        if not file_path.exists():
            raise DocumentIngestionError(f"File not found: {file_path}")
        
        extension = file_path.suffix.lower()
        logger.info(f"Loading document: {file_path.name} ({extension})")
        
        if extension == '.pdf':
            return self._load_pdf(file_path)
        elif extension == '.txt':
            return self._load_txt(file_path)
        else:
            raise DocumentIngestionError(f"Unsupported file type: {extension}")
    
    @handle_errors
    def _load_pdf(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Load and chunk a PDF document.
        
        Args:
            file_path: Path to the PDF
            
        Returns:
            List of chunks with metadata
        """
        try:
            reader = PdfReader(file_path)
            text = ""
            page_map = []
            
            for page_num, page in enumerate(reader.pages, 1):
                page_text = page.extract_text() or ""
                text += page_text + "\n"
                # Map pages to text ranges
                page_map.append({
                    'page': page_num,
                    'start': len(text) - len(page_text) - 1,
                    'end': len(text)
                })
            
            if not text.strip():
                raise DocumentIngestionError("PDF contains no extractable text")
            
            return self._chunk_with_page_mapping(text, page_map, file_path.name)
            
        except Exception as e:
            raise DocumentIngestionError(f"Failed to load PDF {file_path.name}: {str(e)}")
    
    @handle_errors
    def _load_txt(self, file_path: Path) -> List[Dict[str, Any]]:
        """
        Load and chunk a TXT document.
        
        Args:
            file_path: Path to the TXT file
            
        Returns:
            List of chunks with metadata
        """
        try:
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
            
            if not text.strip():
                raise DocumentIngestionError("TXT file is empty")
            
            # Create chunks with no page mapping
            chunks = self.text_splitter.split_text(text)
            
            return [
                {
                    'text': chunk,
                    'metadata': {
                        'source': file_path.name,
                        'chunk_id': generate_chunk_id(chunk, file_path.name, idx),
                        'page': None,
                        'chunk_index': idx,
                    }
                }
                for idx, chunk in enumerate(chunks)
            ]
            
        except Exception as e:
            raise DocumentIngestionError(f"Failed to load TXT {file_path.name}: {str(e)}")
    
    def _chunk_with_page_mapping(self, text: str, page_map: List[Dict], filename: str) -> List[Dict[str, Any]]:
        """
        Chunk text with page mapping for PDFs.
        
        Args:
            text: Full document text
            page_map: Page mapping information
            filename: Source filename
            
        Returns:
            List of chunks with metadata
        """
        chunks = self.text_splitter.split_text(text)
        result = []
        
        for idx, chunk in enumerate(chunks):
            # Find which page this chunk belongs to
            chunk_start = text.find(chunk)
            page_num = None
            
            if chunk_start != -1:
                # Find the page that contains this chunk
                for page_info in page_map:
                    if page_info['start'] <= chunk_start < page_info['end']:
                        page_num = page_info['page']
                        break
            
            result.append({
                'text': chunk,
                'metadata': {
                    'source': filename,
                    'chunk_id': generate_chunk_id(chunk, filename, idx),
                    'page': page_num,
                    'chunk_index': idx,
                }
            })
        
        return result