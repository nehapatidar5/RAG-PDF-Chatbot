import streamlit as st
import numpy as np
import faiss
import os
import io
import hashlib

from pypdf import PdfReader
from sentence_transformers import SentenceTransformer
from dotenv import load_dotenv
from google import genai


# Page Configuration

st.set_page_config(
    page_title="RAG PDF Chatbot",
    page_icon="📄",
    layout="centered"
)

st.title("📄 RAG PDF Chatbot")

st.write(
    "Upload your PDF and ask questions to get "
    "accurate answers from your document."
)


# Load API Key

load_dotenv()

api_key = os.getenv("GEMINI_API_KEY")

if not api_key:
    try:
        api_key = st.secrets["GEMINI_API_KEY"]
    except (KeyError, FileNotFoundError):
        api_key = None

if not api_key:
    st.error("Gemini API key not found. Please check your configuration.")
    st.stop()

client = genai.Client(api_key=api_key)


# Load Embedding Model

@st.cache_resource
def load_model():
    return SentenceTransformer("all-MiniLM-L6-v2")


model = load_model()


# PDF Text Extraction

@st.cache_data
def extract_pdf_text(pdf_bytes):

    pdf_reader = PdfReader(io.BytesIO(pdf_bytes))

    pages_text = []

    for page_number, page in enumerate(pdf_reader.pages):

        page_text = page.extract_text()

        if page_text:
            pages_text.append({
                "page": page_number + 1,
                "text": page_text
            })

    return pages_text


# Text Chunking

def create_chunks(pages_text):

    chunk_size = 500
    overlap = 50

    chunks = []

    for page in pages_text:

        text = page["text"]
        start = 0

        while start < len(text):

            end = start + chunk_size
            chunk_text = text[start:end]

            if chunk_text.strip():
                chunks.append({
                    "text": chunk_text,
                    "page": page["page"]
                })

            start += chunk_size - overlap

    return chunks


# Generate Embeddings

@st.cache_data
def create_embeddings(chunk_texts):

    embeddings = model.encode(chunk_texts)

    return np.array(
        embeddings,
        dtype="float32"
    )


# Create FAISS Index

@st.cache_resource
def create_faiss_index(embeddings):

    dimension = embeddings.shape[1]

    index = faiss.IndexFlatL2(dimension)

    index.add(embeddings)

    return index


# PDF Upload

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type=["pdf"]
)


if uploaded_file is not None:

    pdf_bytes = uploaded_file.getvalue()

    pdf_hash = hashlib.md5(pdf_bytes).hexdigest()

    if st.session_state.get("pdf_hash") != pdf_hash:

        st.session_state.pdf_hash = pdf_hash
        st.session_state.messages = []

    with st.spinner("Processing your PDF..."):

        pages_text = extract_pdf_text(pdf_bytes)

        if not pages_text:
            st.error("No readable text found in this PDF.")
            st.stop()

        chunks = create_chunks(pages_text)

        if not chunks:
            st.error("No text chunks could be generated.")
            st.stop()

        chunk_texts = [
            chunk["text"] for chunk in chunks
        ]

        embeddings = create_embeddings(chunk_texts)

        index = create_faiss_index(embeddings)

    st.success("PDF uploaded successfully! You can ask questions now.")


    # Chat Interface

    st.subheader("Chat with Your PDF")

    if "messages" not in st.session_state:
        st.session_state.messages = []


    # Display Chat History

    for message in st.session_state.messages:

        with st.chat_message(message["role"]):
            st.markdown(message["content"])


    # User Input

    question = st.chat_input(
        "Ask anything about your PDF..."
    )

    if question:

        # Display User Message

        with st.chat_message("user"):
            st.markdown(question)

        st.session_state.messages.append({
            "role": "user",
            "content": question
        })


        # Retrieval

        question_embedding = model.encode([question])

        question_embedding = np.array(
            question_embedding,
            dtype="float32"
        )

        top_k = min(4, len(chunks))

        distances, indices = index.search(
            question_embedding,
            top_k
        )

        retrieved_chunks = [
            chunks[idx] for idx in indices[0]
        ]

        context = "\n\n".join(
            [
                f"Page {chunk['page']}:\n{chunk['text']}"
                for chunk in retrieved_chunks
            ]
        )


        # Generation Using Gemini

        prompt = f"""
        You are an intelligent AI assistant that can answer
        questions using PDF context and general knowledge.

        Instructions:

        1. If the question is related to the uploaded PDF,
        answer using the retrieved PDF context.

        2. If the question requires analysis or recommendations
        based on the PDF, analyse the available information
        and provide useful suggestions.

        3. If the question is a general knowledge question,
        answer using your general knowledge.

        4. Clearly distinguish between information found in
        the PDF and AI-generated suggestions.

        5. Do not invent personal details, qualifications,
        skills or experience.

        6. If information is not available in the PDF,
        mention that clearly.

        7. Give clear, relevant and easy-to-understand answers.

        8. Mention PDF page numbers whenever applicable.

        PDF Context:
        {context}

        User Question:
        {question}

        Answer:
        """

        with st.chat_message("assistant"):

            with st.spinner("Thinking..."):

                try:

                    response = client.models.generate_content(
                        model="gemini-2.5-flash",
                        contents=prompt
                    )

                    answer = response.text or "No answer was generated."

                except Exception as e:

                    answer = f"Error generating answer: {e}"

            st.markdown(answer)

        st.session_state.messages.append({
            "role": "assistant",
            "content": answer
        })


    # Clear Chat

    if st.button("Clear Chat"):

        st.session_state.messages = []
        st.rerun()