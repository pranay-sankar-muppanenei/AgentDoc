%pip install -qU langchain langchain-community langchain-text-splitters langchain-huggingface sentence-transformers langchain-chroma langchain-google-genai gradio pypdf python-dotenv
import os
import gradio as gr
from google.colab import userdata
from dotenv import load_dotenv

from langchain_community.document_loaders import PyPDFLoader
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_chroma import Chroma
from langchain.chat_models import init_chat_model

load_dotenv()

# --------------------------------------------------
# 1. API KEY CONFIGURATION
# --------------------------------------------------

os.environ["GEMINI_API_KEY"] = userdata.get("GEMINI_API_KEY")
apikey = os.getenv("GEMINI_API_KEY")

if not apikey:
    raise ValueError("GEMINI_API_KEY is not configured.")


# --------------------------------------------------
# 2. INITIALIZE EMBEDDING MODEL
# --------------------------------------------------

embedding_model = HuggingFaceEmbeddings(
    model_name="sentence-transformers/all-mpnet-base-v2"
)


# --------------------------------------------------
# 3. INITIALIZE GEMINI MODEL
# --------------------------------------------------

model = init_chat_model(
    "google_genai:gemini-3.5-flash-lite",
    api_key=apikey
)


# --------------------------------------------------
# 4. SESSION-SPECIFIC VECTOR DATABASES
# --------------------------------------------------

session_stores = {}


# --------------------------------------------------
# 5. PROCESS USER-UPLOADED PDF
# --------------------------------------------------

def process_document(
    pdf_file,
    request: gr.Request,
    progress=gr.Progress()
):

    if pdf_file is None:
        return "Please upload a PDF first."

    try:

        progress(0.1, desc="📄 Reading your PDF document...")

        loader = PyPDFLoader(pdf_file)
        documents = loader.load()

        if not documents:
            return "No readable content found in this PDF."

        progress(0.3, desc="✂️ Splitting document into chunks...")

        text_splitter = RecursiveCharacterTextSplitter(
            chunk_size=1000,
            chunk_overlap=200
        )

        all_splits = text_splitter.split_documents(documents)

        if not all_splits:
            return "Unable to extract text from this document."

        progress(0.5, desc="🧠 Generating embeddings...")

        vector_store = Chroma.from_documents(
            documents=all_splits,
            embedding=embedding_model
        )

        progress(0.9, desc="💾 Storing vectors in ChromaDB...")

        session_stores[request.session_hash] = vector_store

        progress(1.0, desc="✅ Document processing completed!")

        return (
            "### ✅ Document processed successfully!\n\n"
            f"- **Total pages:** {len(documents)}\n"
            f"- **Total chunks:** {len(all_splits)}\n\n"
            "Your document is ready. You can now ask questions!"
        )

    except Exception as e:
        return f"❌ Error processing document: {str(e)}"


# --------------------------------------------------
# 6. RETRIEVE RELEVANT CONTEXT
# --------------------------------------------------

def retrieve_context(query, vector_store, k=2):

    retrieved_docs = vector_store.similarity_search(
        query,
        k=k
    )

    context = "\n\n".join(
        doc.page_content for doc in retrieved_docs
    )

    return context, retrieved_docs


# --------------------------------------------------
# 7. CHAT WITH UPLOADED DOCUMENT
# --------------------------------------------------

def docu_chat(user_query, vector_store):

    context, source_docs = retrieve_context(
        user_query,
        vector_store,
        k=2
    )

    system_message = f"""
    You are a helpful document-based chatbot.

    Answer the user's question using ONLY the
    information available in the provided context.

    If the answer is not available in the context,
    clearly state that the document does not contain
    the required information.

    Do not make up information.

    Context:
    {context}
    """

    messages = [
        {"role": "system", "content": system_message},
        {"role": "user", "content": user_query}
    ]

    response = model.invoke(messages)

    return {
        "answer": response.content,
        "source_documents": source_docs,
        "context_used": context
    }


# --------------------------------------------------
# 8. CHATBOT RESPONSE WITH PROGRESS INDICATORS
# --------------------------------------------------

def chatbot_response(
    user_query,
    request: gr.Request,
    progress=gr.Progress()
):

    if not user_query or not user_query.strip():
        return "Please enter a question.", ""

    vector_store = session_stores.get(request.session_hash)

    if vector_store is None:
        return "Please upload and process a PDF first.", ""

    try:

        progress(0.2, desc="🔍 Searching your document...")

        result = docu_chat(user_query, vector_store)

        progress(0.8, desc="🤖 Gemini has generated your answer. Preparing sources...")

        answer = result["answer"]

        if isinstance(answer, list):
            answer = "\n".join(
                item.get("text", "")
                for item in answer
                if isinstance(item, dict)
            )

        source_output = ""

        for i, doc in enumerate(
            result["source_documents"], 1
        ):

            page = doc.metadata.get("page")

            page_number = (
                page + 1 if page is not None else "Unknown"
            )

            source_output += (
                f"\n### Source {i}\n"
                f"**File:** {os.path.basename(doc.metadata.get('source', 'Unknown'))}\n\n"
                f"**Page:** {page_number}\n\n"
                f"**Content:**\n{doc.page_content}\n\n"
                "---\n"
            )

        progress(1.0, desc="✅ Answer generated successfully!")

        return answer, source_output

    except Exception as e:
        return f"❌ An error occurred: {str(e)}", ""


# --------------------------------------------------
# 9. CUSTOM CSS
# --------------------------------------------------

custom_css = """

.primary-btn {
    background-color: #2563EB !important;
    color: white !important;
    border: none !important;
}

.secondary-btn {
    background-color: #16A34A !important;
    color: white !important;
    border: none !important;
}

.primary-btn:hover {
    background-color: #1D4ED8 !important;
}

.secondary-btn:hover {
    background-color: #15803D !important;
}

button:disabled {
    opacity: 0.6 !important;
    cursor: not-allowed !important;
}

"""


# --------------------------------------------------
# 10. GRADIO USER INTERFACE
# --------------------------------------------------

with gr.Blocks(
    title="Document RAG Chatbot",
    css=custom_css
) as demo:

    gr.Markdown(
        """
        # 📚 Document RAG Chatbot

        Upload your own PDF document and ask questions
        about its contents.

        Powered by LangChain, Hugging Face, ChromaDB
        and Gemini AI.
        """
    )

    # PDF Upload
    pdf_upload = gr.File(
        label="Upload your PDF document",
        file_types=[".pdf"],
        type="filepath"
    )

    process_btn = gr.Button(
        "Process Document",
        variant="primary",
        elem_classes=["primary-btn"]
    )

    upload_status = gr.Markdown()

    gr.Markdown("## Ask Questions")

    question = gr.Textbox(
        label="Your Question",
        placeholder="Ask something about your uploaded document...",
        lines=2
    )

    submit_btn = gr.Button(
        "Get Answer",
        variant="primary",
        elem_classes=["secondary-btn"]
    )

    answer = gr.Markdown(label="Answer")

    with gr.Accordion(
        "View Retrieved Source Documents",
        open=False
    ):
        sources = gr.Markdown()


    # --------------------------------------------------
    # 11. BUTTON EVENT HANDLERS
    # --------------------------------------------------

    # Process PDF with visible progress
    process_btn.click(
        fn=process_document,
        inputs=pdf_upload,
        outputs=upload_status,
        show_progress="full",
        trigger_mode="once"
    )

    # Generate answer with visible progress
    submit_btn.click(
        fn=chatbot_response,
        inputs=question,
        outputs=[answer, sources],
        show_progress="full",
        trigger_mode="once"
    )

    # Generate answer when pressing Enter
    question.submit(
        fn=chatbot_response,
        inputs=question,
        outputs=[answer, sources],
        show_progress="full",
        trigger_mode="once"
    )


# --------------------------------------------------
# 12. LAUNCH APPLICATION
# --------------------------------------------------

if __name__ == "__main__":

    demo.queue().launch(
        share=True
    )
