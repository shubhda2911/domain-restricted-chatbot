"""
Data ingestion pipeline for loading educational documents and database data
"""
import os
import json
import pandas as pd
from typing import List, Dict, Any, Optional
from pathlib import Path
import PyPDF2
from docx import Document
from langchain_text_splitters import RecursiveCharacterTextSplitter
from config import data_config
import logging

logging.basicConfig(level=logging.INFO)
logger = logging.getLogger(__name__)

class DataIngestor:
    """Handles loading and preprocessing of domain-specific data"""
    
    def __init__(self):
        self.text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=data_config.CHUNK_SIZE,
            chunk_overlap=data_config.CHUNK_OVERLAP,
            length_function=len,
            separators=["\n\n", "\n", " ", ""]
        )
    
    def load_documents(self, directory_path: str) -> List[Dict[str, Any]]:
        """
        Load all supported documents from a directory
        Returns list of dictionaries with 'text' and 'metadata'
        """
        documents = []
        directory = Path(directory_path)
        
        if not directory.exists():
            logger.warning(f"Directory {directory_path} does not exist")
            return documents
        
        for file_path in directory.rglob("*"):
            if file_path.suffix.lower() in data_config.SUPPORTED_EXTENSIONS:
                try:
                    file_docs = self._load_single_document(file_path)
                    documents.extend(file_docs)
                    logger.info(f"Loaded {len(file_docs)} chunks from {file_path}")
                except Exception as e:
                    logger.error(f"Error loading {file_path}: {e}")
        
        return documents
    
    def _load_single_document(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load a single document based on its extension"""
        text = ""
        metadata = {
            "source": str(file_path),
            "filename": file_path.name,
            "extension": file_path.suffix.lower()
        }
        
        if file_path.suffix.lower() == '.pdf':
            text = self._read_pdf(file_path)
        elif file_path.suffix.lower() == '.txt':
            with open(file_path, 'r', encoding='utf-8') as f:
                text = f.read()
        elif file_path.suffix.lower() == '.docx':
            text = self._read_docx(file_path)
        elif file_path.suffix.lower() == '.json':
            return self._load_json_database(file_path)
        elif file_path.suffix.lower() == '.csv':
            return self._load_csv_database(file_path)
        else:
            raise ValueError(f"Unsupported file type: {file_path.suffix}")
        
        # Split text into chunks
        chunks = self.text_splitter.split_text(text)
        
        # Create document objects with metadata
        documents = []
        for i, chunk in enumerate(chunks):
            doc_metadata = metadata.copy()
            doc_metadata["chunk_id"] = i
            documents.append({
                "text": chunk,
                "metadata": doc_metadata
            })
        
        return documents
    
    def _read_pdf(self, file_path: Path) -> str:
        """Extract text from PDF file"""
        text = ""
        with open(file_path, 'rb') as file:
            pdf_reader = PyPDF2.PdfReader(file)
            for page_num in range(len(pdf_reader.pages)):
                page = pdf_reader.pages[page_num]
                text += page.extract_text()
        return text
    
    def _read_docx(self, file_path: Path) -> str:
        """Extract text from DOCX file"""
        doc = Document(file_path)
        return "\n".join([paragraph.text for paragraph in doc.paragraphs])
    
    def _load_json_database(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load and structure data from JSON database"""
        with open(file_path, 'r', encoding='utf-8') as f:
            data = json.load(f)
        
        documents = []
        # Assuming JSON is a list of records or a dictionary
        if isinstance(data, list):
            for i, record in enumerate(data):
                # Convert record to text representation
                text = self._format_record_as_text(record)
                metadata = {
                    "source": str(file_path),
                    "filename": file_path.name,
                    "record_id": i,
                    "data_type": "database"
                }
                documents.append({
                    "text": text,
                    "metadata": metadata
                })
        elif isinstance(data, dict):
            text = self._format_record_as_text(data)
            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "data_type": "database"
            }
            documents.append({
                "text": text,
                "metadata": metadata
            })
        
        return documents
    
    def _load_csv_database(self, file_path: Path) -> List[Dict[str, Any]]:
        """Load and structure data from CSV database"""
        df = pd.read_csv(file_path)
        documents = []
        
        for idx, row in df.iterrows():
            text = f"Database record {idx}:\n"
            for column, value in row.items():
                text += f"{column}: {value}\n"
            
            metadata = {
                "source": str(file_path),
                "filename": file_path.name,
                "record_id": idx,
                "data_type": "database"
            }
            
            documents.append({
                "text": text,
                "metadata": metadata
            })
        
        return documents
    
    def _format_record_as_text(self, record: Any) -> str:
        """Convert a database record to text format"""
        if isinstance(record, dict):
            text_lines = []
            for key, value in record.items():
                text_lines.append(f"{key}: {value}")
            return "\n".join(text_lines)
        else:
            return str(record)
    
    def validate_documents(self, documents: List[Dict[str, Any]]) -> List[Dict[str, Any]]:
        """Validate and clean document texts"""
        validated = []
        for doc in documents:
            text = doc["text"].strip()
            if text and len(text) > 10:  # Minimum length check
                doc["text"] = text
                validated.append(doc)
        return validated