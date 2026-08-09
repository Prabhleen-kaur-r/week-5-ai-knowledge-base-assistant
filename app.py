"""
Main Streamlit application for the AI Knowledge Base Assistant.
"""

import os
import json  # ADDED: For JSON cleanup
import sys
import streamlit as st
from pathlib import Path
from typing import List, Dict, Any
import tempfile

# Add project root to path
sys.path.append(str(Path(__file__).parent))

from rag.pipeline import RAGPipeline
from utils.logging_config import setup_logging
from utils.error_handler import handle_errors

# Setup logging
logger = setup_logging()

# Page configuration
st.set_page_config(
    page_title="AI Knowledge Base Assistant",
    page_icon="🧠",
    layout="wide",
    initial_sidebar_state="expanded"
)


# Load custom CSS
def load_css():
    with open("assets/styles.css", "r") as f:
        st.markdown(
            f"<style>{f.read()}</style>",
            unsafe_allow_html=True
        )


# Initialize session state
if 'pipeline' not in st.session_state:
    st.session_state.pipeline = None

if 'documents' not in st.session_state:
    st.session_state.documents = []

if 'processed' not in st.session_state:
    st.session_state.processed = False

if 'messages' not in st.session_state:
    st.session_state.messages = []

if 'query_history' not in st.session_state:
    st.session_state.query_history = []

# Used to reset the file uploader visually
if 'uploader_key' not in st.session_state:
    st.session_state.uploader_key = 0


class KnowledgeBaseApp:
    """Main application class for the Streamlit UI."""

    def __init__(self):
        """Initialize the application."""
        self.logger = logger
        self.setup_pipeline()
        self.render_sidebar()
        self.render_main()

    def setup_pipeline(self):
        """Initialize the RAG pipeline if needed."""

        if st.session_state.pipeline is None:
            try:
                with st.spinner(
                    "Initializing AI Knowledge Base Assistant..."
                ):
                    st.session_state.pipeline = RAGPipeline()

            except Exception as e:
                st.error(
                    f"❌ Failed to initialize pipeline: {str(e)}"
                )
                self.logger.error(
                    f"Pipeline initialization error: {str(e)}"
                )

    def render_sidebar(self):
        """Render the sidebar with controls and info."""

        with st.sidebar:

            st.title("🧠 Knowledge Base")
            st.markdown("---")

            # -----------------------------
            # Document upload section
            # -----------------------------

            st.subheader("📄 Upload Documents")

            uploaded_files = st.file_uploader(
                "Upload company documents",
                type=['pdf', 'txt'],
                accept_multiple_files=True,
                key=f"document_uploader_{st.session_state.uploader_key}",
                help="Supported formats: PDF, TXT"
            )

            if uploaded_files:
                if st.button(
                    "📥 Process Documents",
                    type="primary"
                ):
                    self.process_documents(uploaded_files)

            st.markdown("---")

            # -----------------------------
            # Knowledge base statistics
            # -----------------------------

            st.subheader("📊 Statistics")

            if st.session_state.processed:

                stats = st.session_state.pipeline.get_stats()

                col1, col2 = st.columns(2)

                with col1:
                    st.metric(
                        "Documents",
                        stats['documents']
                    )

                with col2:
                    st.metric(
                        "Chunks",
                        stats['chunks']
                    )

            else:
                st.info(
                    "No documents processed yet."
                )

            st.markdown("---")

            # -----------------------------
            # Clear knowledge base
            # -----------------------------

            if st.button(
                "🗑️ Clear Knowledge Base",
                type="secondary"
            ):
                self.clear_knowledge_base()

            # -----------------------------
            # Query history
            # -----------------------------

            if st.session_state.query_history:

                st.markdown("---")
                st.subheader("📝 Query History")

                for q in st.session_state.query_history[-5:]:
                    st.caption(
                        f"❓ {q[:50]}..."
                    )

            st.markdown("---")

            st.caption(
                "v1.0.0 - Advanced RAG Pipeline"
            )

    # -----------------------------
    # Document processing
    # -----------------------------

    @handle_errors
    def process_documents(self, uploaded_files):
        """Process uploaded documents."""

        if not st.session_state.pipeline:
            st.error(
                "Pipeline not initialized. Please refresh the page."
            )
            return

        progress_bar = st.progress(0)
        status_text = st.empty()

        try:

            # Save uploaded files to temporary directory
            temp_dir = tempfile.mkdtemp()
            file_paths = []

            for i, uploaded_file in enumerate(uploaded_files):

                status_text.text(
                    f"📥 Processing {uploaded_file.name}..."
                )

                # Save file
                file_path = os.path.join(
                    temp_dir,
                    uploaded_file.name
                )

                with open(file_path, 'wb') as f:
                    f.write(
                        uploaded_file.getbuffer()
                    )

                file_paths.append(file_path)

                progress_bar.progress(
                    (i + 1) / len(uploaded_files)
                )

            # Ingest documents
            status_text.text(
                "🧠 Creating embeddings..."
            )

            result = (
                st.session_state.pipeline
                .ingest_documents(file_paths)
            )

            # Update session state
            st.session_state.processed = True

            st.session_state.documents.extend(
                [f.name for f in uploaded_files]
            )

            # Clean up temporary files
            for path in file_paths:
                try:
                    os.remove(path)
                except Exception:
                    pass

            try:
                os.rmdir(temp_dir)
            except Exception:
                pass

            progress_bar.progress(1.0)
            status_text.empty()

            st.success(
                f"✅ Successfully processed "
                f"{len(uploaded_files)} documents!"
            )

            self.logger.info(
                f"Processed {len(uploaded_files)} documents"
            )

        except Exception as e:

            st.error(
                f"❌ Error processing documents: {str(e)}"
            )

            self.logger.error(
                f"Document processing error: {str(e)}"
            )

    # -----------------------------
    # Clear knowledge base
    # -----------------------------

    def clear_knowledge_base(self):
        """Clear the knowledge base."""

        if st.session_state.pipeline:

            # Clear FAISS/vector store
            st.session_state.pipeline.vector_store.clear()

            # Reset document statistics
            st.session_state.pipeline.document_count = 0
            st.session_state.pipeline.chunk_count = 0

            # Reset hybrid search index
            st.session_state.pipeline.hybrid_search._build_bm25_index()

        # Clear application state
        st.session_state.documents = []
        st.session_state.processed = False
        st.session_state.query_history = []
        st.session_state.messages = []

        # Change uploader key.
        # This causes Streamlit to create a fresh uploader
        # instead of trying to modify the existing widget state.
        st.session_state.uploader_key += 1

        st.success(
            "🗑️ Knowledge base cleared!"
        )

        # Rerun so the UI reflects the cleared state
        st.rerun()

    # -----------------------------
    # Main content
    # -----------------------------

    def render_main(self):
        """Render the main content area."""

        # ============================================================
        # REPLACED: Custom HTML title with emoji
        # ============================================================
        st.markdown(
            """
            <h1 class="main-title">
                <span class="title-brain">🧠</span>
                AI Knowledge Base Assistant
            </h1>
            """,
            unsafe_allow_html=True
        )

        st.markdown(
            """
            Ask questions about your company documents.
            Upload PDFs or TXT files to build your knowledge
            base and get accurate answers with citations.
            """
        )

        # Status indicators
        if st.session_state.processed:

            st.success(
                f"✅ Knowledge base ready: "
                f"{len(st.session_state.documents)} "
                f"documents processed"
            )

        else:

            st.info(
                "📂 Upload documents to build your "
                "knowledge base"
            )

        st.markdown("---")

        # Chat interface
        self.render_chat()

    # -----------------------------
    # Chat interface
    # -----------------------------

    def render_chat(self):
        """Render the chat interface."""

        # Display chat messages
        for message in st.session_state.messages:

            with st.chat_message(
                message["role"]
            ):
                self.render_message(message)

        # Input
        if prompt := st.chat_input(
            "Ask a question about your documents..."
        ):

            if not st.session_state.processed:

                st.warning(
                    "Please upload and process documents first."
                )

                return

            # Add user message
            st.session_state.messages.append(
                {
                    "role": "user",
                    "content": prompt
                }
            )

            st.session_state.query_history.append(
                prompt
            )

            # Show user message
            with st.chat_message("user"):
                st.write(prompt)

            # Get response
            with st.chat_message("assistant"):

                with st.spinner(
                    "🧠 Thinking..."
                ):

                    response = self.get_response(
                        prompt
                    )

                    self.render_message(
                        {
                            "role": "assistant",
                            "content": response
                        }
                    )

                    st.session_state.messages.append(
                        {
                            "role": "assistant",
                            "content": response
                        }
                    )

    # -----------------------------
    # Get RAG response
    # -----------------------------

    @handle_errors
    def get_response(
        self,
        question: str
    ) -> Dict[str, Any]:
        """
        Get response from the RAG pipeline.

        Args:
            question: User question

        Returns:
            Structured response
        """

        if not st.session_state.pipeline:

            return {
                "answer": "Pipeline not initialized.",
                "key_points": ["Error"],
                "confidence": "low",
                "sources": []
            }

        response = (
            st.session_state.pipeline
            .query(question)
        )

        return response

    # -----------------------------
    # Render chat message - REVISED with JSON cleanup
    # -----------------------------

    def render_message(
        self,
        message: Dict[str, Any]
    ):
        """Render a message in the chat interface."""

        if message["role"] == "user":

            st.write(
                message["content"]
            )

        else:

            content = message["content"]

            # Check if content is a structured response
            if isinstance(content, dict):

                # ============================================================
                # Clean up the answer if it contains JSON artifacts
                # ============================================================
                answer = content.get("answer", "No answer available")
                
                # Remove any JSON wrapping
                if isinstance(answer, str):
                    answer = answer.strip('"\'')
                    # If it looks like JSON, try to parse it
                    if answer.startswith('{') or answer.startswith('['):
                        try:
                            parsed = json.loads(answer)
                            if isinstance(parsed, dict) and 'answer' in parsed:
                                answer = parsed['answer']
                            elif isinstance(parsed, str):
                                answer = parsed
                        except:
                            pass

                st.markdown("**Answer:**")
                st.write(answer)

                # ============================================================
                # Key points - clean up
                # ============================================================
                key_points = content.get("key_points", [])

                if key_points:
                    st.markdown("**Key Points:**")
                    for point in key_points:
                        # Clean up point
                        if isinstance(point, str):
                            point = point.strip('"\'')
                            if point and not point.startswith('{'):
                                st.markdown(f"• {point}")

                # ============================================================
                # Confidence
                # ============================================================
                confidence = content.get("confidence", "unknown")
                
                # Clean up confidence
                if isinstance(confidence, str):
                    confidence = confidence.strip('"\'')
                
                confidence_emoji = {
                    "high": "🟢",
                    "medium": "🟡",
                    "low": "🔴"
                }.get(
                    confidence.lower(),
                    "⚪"
                )

                st.markdown(
                    f"**Confidence:** "
                    f"{confidence_emoji} "
                    f"{confidence.title()}"
                )

                # ============================================================
                # Sources
                # ============================================================
                sources = content.get("sources", [])

                if sources:
                    with st.expander("📚 Sources Used"):
                        for source in sources:
                            if isinstance(source, str):
                                source = source.strip('"\'')
                                if source:
                                    st.markdown(f"• {source}")

                        # Show retrieved chunks if available
                        if content.get("retrieved_chunks"):
                            st.markdown("---")
                            st.markdown("**Retrieved Text:**")
                            chunks = content.get("retrieved_chunks", [])
                            for chunk in chunks[:3]:
                                source = chunk.get('metadata', {}).get('source', 'Unknown')
                                st.caption(f"From: {source}")
                                text = chunk.get('text', '')[:300]
                                st.text(text + "...")
                                st.markdown("---")

            else:

                # ============================================================
                # Fallback for plain text responses
                # ============================================================
                text = str(content)
                
                # Try to parse if it looks like JSON
                if text.startswith('{'):
                    try:
                        parsed = json.loads(text)
                        if isinstance(parsed, dict):
                            if 'answer' in parsed:
                                st.markdown("**Answer:**")
                                st.write(parsed.get('answer', text))
                                return
                    except:
                        pass
                
                st.write(text)


# -----------------------------
# Main application entry point
# -----------------------------

def main():
    """Main application entry point."""

    try:

        app = KnowledgeBaseApp()

    except Exception as e:

        st.error(
            f"❌ Application error: {str(e)}"
        )

        logger.error(
            f"Application error: {str(e)}"
        )


if __name__ == "__main__":

    # Load CSS
    try:

        with open(
            "assets/styles.css",
            "r"
        ) as f:

            st.markdown(
                f"<style>{f.read()}</style>",
                unsafe_allow_html=True
            )

    except Exception:
        pass

    main()