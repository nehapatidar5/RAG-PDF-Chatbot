# RAG-Based PDF Chatbot

An AI-powered PDF Question Answering Chatbot built using Retrieval-Augmented Generation (RAG). It allows users to upload PDF documents and ask questions to receive relevant, context-aware answers based on the document content.

### Project Links

- GitHub: https://github.com/nehapatidar5/RAG-PDF-Chatbot
- Live Demo: https://rag-pdf-chatbot-dsyrjvks6jqougwicwzgsi.streamlit.app/

### Features

- Upload PDF documents and ask questions about their content.
- Extract text from PDF documents using PyPDF.
- Split extracted text into smaller overlapping chunks.
- Generate text embeddings using Sentence Transformers.
- Store and retrieve relevant document chunks using FAISS.
- Generate context-aware answers using Google Gemini.
- Display relevant page references with generated answers.
- Interactive conversational chat interface.
- Maintains chat history during the session.

### Technologies Used

- Python
- Streamlit
- PyPDF
- Sentence Transformers
- FAISS
- Google Gemini
- NumPy
- Python Dotenv

### Project Workflow

The chatbot follows the Retrieval-Augmented Generation (RAG) pipeline:

1. **PDF Upload:** Users upload a PDF document through the Streamlit interface.
2. **Text Extraction:** Extracted text is collected from PDF pages using PyPDF.
3. **Text Chunking:** The extracted text is divided into smaller overlapping chunks.
4. **Embedding Generation:** Sentence Transformers converts text chunks into numerical embeddings.
5. **Vector Indexing:** FAISS stores the embeddings for efficient similarity search.
6. **Retrieval:** The user's question is converted into an embedding, and FAISS retrieves the most relevant document chunks.
7. **Answer Generation:** Retrieved context and the user's question are passed to Google Gemini to generate relevant answers.
8. **Response Display:** The chatbot displays context-aware answers along with relevant page references.

### Installation and Setup

1. Clone the Repository

git clone (https://github.com/nehapatidar5/RAG-PDF-Chatbot)

2. Navigate to the Project Directory

cd RAG-PDF-Chatbot

3. Install Dependencies

pip install -r requirements.txt

4. Run the Application

python -m streamlit run app.py

### Future Improvements

- Support for multiple PDF uploads.
- Improved conversational memory.
- Chat history download functionality.
- Support for additional document formats.

### Author

Neha Patidar

B.Tech in Computer Science

**"GitHub Profile"** (https://github.com/nehapatidar5)