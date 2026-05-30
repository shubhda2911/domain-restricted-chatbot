Domain-Restricted AI Chatbot with RAG
A production-ready, domain-restricted chatbot that answers questions only using information from your educational documents and database content. The system uses Retrieval-Augmented Generation (RAG) to ensure the LLM never relies on its general knowledge.

🚀 Features
Strict Domain Restriction: Answers ONLY using retrieved context from your documents

Retrieval-Augmented Generation (RAG): Combines document retrieval with LLM generation

Multiple Data Formats: Supports PDF, TXT, DOCX, JSON, and CSV files

Vector Search: Efficient similarity search using embeddings

Safety Guardrails: Automatic detection and rejection of out-of-domain queries

Production Ready: Logging, error handling, and modular architecture

Interactive Chat: Command-line interface for testing and deployment

📋 Prerequisites
Python 3.8+

8GB+ RAM (16GB recommended for larger models)

10GB+ free disk space

CUDA-capable GPU (optional, for faster inference)

🛠️ Installation
1. Clone and Setup
bash
# Create project directory
git clone <repository-url>
cd domain_chatbot

# Create virtual environment
python -m venv venv

# Activate virtual environment
# On Linux/Mac:
source venv/bin/activate
# On Windows:
venv\Scripts\activate

# Install dependencies
pip install -r requirements.txt
2. Additional Dependencies (for document processing)
bash
pip install "unstructured[pdf,docx]" pillow pillow_heif
🏗️ Project Structure
text
domain_chatbot/
├── config.py              # Configuration settings
├── data_ingestion.py      # Document loading and processing
├── embeddings.py          # Embedding generation
├── vector_store.py        # Vector database management
├── retrieval.py           # Context retrieval system
├── response_generator.py  # LLM response generation
├── safety_guardrails.py   # Domain restriction enforcement
├── main.py               # Main application entry point
├── requirements.txt      # Python dependencies
├── chatbot.log          # Application logs (generated)
├── vector_store/        # Vector database storage (generated)
└── data/
    └── documents/       # Your educational documents go here
📁 Data Preparation
Place your educational documents in the data/documents/ directory:

Supported Formats:
Text Files (.txt): Plain text documents

PDF Files (.pdf): Academic papers, textbooks

Word Documents (.docx): Course materials

JSON Files (.json): Structured data, databases

CSV Files (.csv): Tabular data

Example Files:
biology.txt:

text
Cell Biology Basics:
- All living organisms are composed of cells
- Two main cell types: prokaryotic and eukaryotic
- Key organelles: nucleus, mitochondria, chloroplasts
courses.json:

json
[
  {
    "course_id": "BIO101",
    "name": "Introduction to Biology",
    "topics": ["Cell Structure", "Genetics", "Evolution"],
    "credits": 3
  }
]
🚦 Quick Start
1. Initialize the Knowledge Base
bash
# Create the directory structure
mkdir -p data/documents
mkdir -p vector_store

# Add your documents to data/documents/

# Initialize the vector database
python main.py --init
2. Start Interactive Chat
bash
python main.py --interactive
3. Ask a Single Question
bash
python main.py --query "What is cell biology?"
⚙️ Configuration
Edit config.py to customize:

Model Settings
python
# Choose your LLM (requires appropriate hardware)
MODEL_NAME = "google/flan-t5-large"  # Balanced choice
# Alternatives:
# "microsoft/phi-2"  # Small, efficient
# "mistralai/Mistral-7B-Instruct-v0.1"  # Powerful, needs more RAM
# "meta-llama/Llama-2-7b-chat-hf"  # Requires HuggingFace auth

# Embedding model for document similarity
EMBEDDING_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
Retrieval Settings
python
SIMILARITY_TOP_K = 3  # Number of documents to retrieve
SCORE_THRESHOLD = 0.7  # Minimum similarity score (0-1)
Response Settings
python
MAX_NEW_TOKENS = 200  # Maximum response length
TEMPERATURE = 0.1  # Lower = more deterministic responses
🎯 Usage Examples
Command Line Options
bash
# Initialize knowledge base
python main.py --init

# Force rebuild vector database
python main.py --init --force-rebuild

# Interactive chat session
python main.py --interactive

# Single query mode
python main.py --query "What topics are covered in BIO101?"

# Show system information
python main.py --info

# Specify custom data directory
python main.py --interactive --data-dir ./my_documents/
Interactive Session Example
text
$ python main.py --interactive

============================================================
Domain-Restricted Educational Chatbot
============================================================
Type 'quit' or 'exit' to end the session.
Type 'stats' to see retrieval statistics.
============================================================

You: What is photosynthesis?

Assistant: Photosynthesis is the process by which plants convert light 
energy into chemical energy. It occurs in chloroplasts and follows the 
equation: 6CO2 + 6H2O → C6H12O6 + 6O2. [Source: data/documents/biology.txt]

You: Who is the president of the United States?

Assistant: I am only trained to answer questions based on the provided 
educational and database content.

You: stats

Knowledge Base Stats:
- Documents: 42
- Collection: educational_content
- Vector Store: ./vector_store
🔧 Advanced Usage
Adding Domain-Specific Keywords
Edit safety_guardrails.py to add domain keywords for better query filtering:

python
DOMAIN_KEYWORDS = ["biology", "chemistry", "physics", "course", "lecture", "textbook"]
Custom Document Processors
Extend the DataIngestor class in data_ingestion.py to support additional file formats or custom parsing logic.

Using Different Vector Databases
Switch between ChromaDB and FAISS by modifying VECTOR_DB_TYPE in config.py:

python
VECTOR_DB_TYPE = "faiss"  # Alternative: "chroma"
Monitoring and Logging
Application logs: chatbot.log

Vector database: vector_store/ directory

Query history is logged for monitoring and improvement

🛡️ Safety and Guardrails
The system includes multiple safety layers:

Query Validation: Checks for out-of-domain patterns

Similarity Thresholding: Only uses context above confidence threshold

Response Verification: Ensures responses are based on retrieved context

Automatic Refusal: Returns predefined message for out-of-domain queries

Example refusal response:

text
"I am only trained to answer questions based on the provided educational and database content."
📊 Performance Tuning
For Better Accuracy:
Increase SIMILARITY_TOP_K (more context)

Decrease SCORE_THRESHOLD (lower similarity requirement)

Use larger embedding models

For Faster Performance:
Use smaller models (microsoft/phi-2)

Decrease SIMILARITY_TOP_K

Use GPU acceleration

Optimize chunk size in config.py

Memory Requirements:
Small: flan-t5-large (~3GB RAM)

Medium: Llama-2-7B (~14GB RAM)

Large: Mistral-7B (~16GB RAM)

🔍 Troubleshooting
Common Issues:
"No documents loaded"

Ensure documents are in data/documents/

Check file extensions are supported

Verify file permissions

"Model loading failed"

Check internet connection for model download

Verify sufficient RAM/VRAM

Try smaller model in config.py

"No relevant documents found"

Add more documents to knowledge base

Lower SCORE_THRESHOLD in config

Check document content relevance

Slow performance

Use GPU if available

Reduce MAX_NEW_TOKENS

Use smaller embedding model

Logs and Debugging:
Check chatbot.log for detailed error messages

Enable debug logging: logging.getLogger().setLevel(logging.DEBUG)

Monitor memory usage with system tools

📈 Scaling and Deployment
For Production:
Database Backend: Replace ChromaDB with PostgreSQL + pgvector

API Layer: Wrap in FastAPI/Flask REST API

Authentication: Add user authentication

Monitoring: Integrate with Prometheus/Grafana

Caching: Implement Redis for frequent queries

Cloud Deployment:
AWS: SageMaker + RDS + S3

Google Cloud: Vertex AI + Cloud SQL + Cloud Storage

Azure: Azure ML + Azure SQL + Blob Storage

🤝 Contributing
Fork the repository

Create a feature branch

Make your changes

Add tests if applicable

Submit a pull request

Development Setup:
bash
# Install development dependencies
pip install -r requirements-dev.txt

# Run tests
pytest tests/

# Format code
black .
isort .
📄 License
This project is licensed under the MIT License - see the LICENSE file for details.

🙏 Acknowledgments
Hugging Face for transformer models

ChromaDB for vector database

LangChain for RAG framework inspiration

Sentence Transformers for embeddings

📚 Resources
Hugging Face Documentation

ChromaDB Documentation

RAG Paper

Transformers Course

🆘 Support
For issues and questions:

Check the troubleshooting section

Review the logs in chatbot.log

Search existing GitHub issues

Create a new issue with detailed information
