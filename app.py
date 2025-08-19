# --- Set ALL cache directories BEFORE any other imports ---
import os
# IMPORTANT: Make sure you have created this folder on your D: drive or another drive with space
cache_dir = "D:/huggingface_cache"
os.environ['HF_HOME'] = cache_dir
os.environ['SENTENCE_TRANSFORMERS_HOME'] = cache_dir
os.environ['TORCH_HOME'] = cache_dir

import streamlit as st
from dotenv import load_dotenv
from PyPDF2 import PdfReader
from langchain.text_splitter import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_ollama.llms import OllamaLLM
from langchain.chains import ConversationalRetrievalChain
from langchain.memory import ConversationBufferMemory
from langchain.prompts import PromptTemplate
import speech_recognition as sr
from streamlit_mic_recorder import mic_recorder

# --- Helper Functions ---

def get_pdf_text(pdf_docs):
    """Extracts text from a list of uploaded PDF files."""
    text = ""
    for pdf in pdf_docs:
        pdf_reader = PdfReader(pdf)
        for page in pdf_reader.pages:
            page_text = page.extract_text()
            if page_text:
                text += page_text
    return text

def get_text_chunks(text):
    """Splits a large text into smaller, overlapping chunks."""
    text_splitter = RecursiveCharacterTextSplitter(
        chunk_size=1000,
        chunk_overlap=200,
        length_function=len
    )
    chunks = text_splitter.split_text(text)
    return chunks

def get_vectorstore(text_chunks):
    """Creates a vector store from text chunks using multilingual embeddings."""
    embeddings = HuggingFaceEmbeddings(model_name="paraphrase-multilingual-MiniLM-L12-v2")
    vectorstore = Chroma.from_texts(texts=text_chunks, embedding=embeddings)
    return vectorstore

# --- MODIFIED FUNCTION: Using a highly structured prompt and stop sequence ---
def get_conversation_chain(vectorstore):
    """Creates a conversational retrieval chain with a very strict prompt."""

    # This new prompt uses XML-style tags to give the model clear instructions.
    prompt_template = """
    <instructions>
    You are a helpful assistant. Answer the user's question based ONLY on the provided context.
    If the context does not contain the answer, say "The answer is not available in the document."
    Keep the answer concise and in English.
    </instructions>

    <context>
    {context}
    </context>

    <chat_history>
    {chat_history}
    </chat_history>

    <question>
    {question}
    </question>

    <answer>
    """
    PROMPT = PromptTemplate.from_template(prompt_template)

    # --- THIS IS THE KEY CHANGE ---
    # We tell the model to stop as soon as it tries to close the <answer> tag.
    llm = OllamaLLM(model="gemma:2b", stop=["</answer>"])

    memory = ConversationBufferMemory(
        memory_key='chat_history', return_messages=True, output_key='answer')

    conversation_chain = ConversationalRetrievalChain.from_llm(
        llm=llm,
        retriever=vectorstore.as_retriever(),
        memory=memory,
        return_source_documents=True,
        combine_docs_chain_kwargs={"prompt": PROMPT}
    )
    return conversation_chain


def handle_user_input(user_question):
    """Processes user question, gets response, and updates chat history."""
    if st.session_state.conversation:
        with st.spinner("Thinking..."):
            response = st.session_state.conversation.invoke({'question': user_question})
            st.session_state.chat_history = response['chat_history']
    else:
        st.warning("Please upload and process a document first.")


# --- Main Application (No changes below this line) ---

def main():
    """Main function to run the Streamlit application."""
    load_dotenv()
    st.set_page_config(page_title="BabyQA (Local)", page_icon="👶")
    st.header("BabyQA - Your FREE Local Doc Assistant 💬")

    if "conversation" not in st.session_state:
        st.session_state.conversation = None
    if "chat_history" not in st.session_state:
        st.session_state.chat_history = None

    with st.sidebar:
        st.subheader("Your Documents")
        pdf_docs = st.file_uploader(
            "Upload your PDFs here and click 'Process'", accept_multiple_files=True, type='pdf')

        if st.button("Process"):
            if pdf_docs:
                with st.spinner("Processing..."):
                    raw_text = get_pdf_text(pdf_docs)
                    if raw_text:
                        text_chunks = get_text_chunks(raw_text)
                        vectorstore = get_vectorstore(text_chunks)
                        st.session_state.conversation = get_conversation_chain(vectorstore)
                        st.success("Processing complete! Ready for questions.")
                    else:
                        st.warning("Could not extract text from the PDF(s).")
            else:
                st.warning("Please upload at least one PDF document.")

    st.write("Welcome! This app runs 100% locally on your computer.")

    if st.session_state.chat_history:
        for i, message in enumerate(st.session_state.chat_history):
            if i % 2 == 0:
                st.write(f"**You:** {message.content}")
            else:
                st.write(f"**BabyQA:** {message.content}")

    user_question = st.text_input("Ask a question about your document:", key="text_input")
    if user_question:
        handle_user_input(user_question)
        st.rerun()

    st.write("Or ask by voice:")
    audio = mic_recorder(start_prompt="Start recording", stop_prompt="Stop recording", key='recorder')

    if audio and 'bytes' in audio:
        with st.spinner("Transcribing audio locally..."):
            try:
                r = sr.Recognizer()
                with sr.AudioData(audio['bytes'], audio['sample_rate'], audio['sample_width']) as source:
                    transcript = r.recognize_whisper(source, model="base")
                
                handle_user_input(transcript)
                st.rerun()
            except sr.UnknownValueError:
                st.error("Whisper could not understand the audio.")
            except sr.RequestError as e:
                st.error(f"Could not request results from Whisper service; {e}")
            except Exception as e:
                st.error(f"An error occurred during transcription: {e}")

if __name__ == '__main__':
    main()
