import streamlit as st

from chat import main


# ---------------- PAGE CONFIG ---------------- #

st.set_page_config(
    page_title="Smart PDF Chatbot",
    layout="wide"
)


# ---------------- CUSTOM CSS ---------------- #

st.markdown(
    """
    <style>

    .main {
        background-color: #f5f5f5;
    }

    .stTextInput input {
        border-radius: 10px;
    }

    .stButton button {
        border-radius: 10px;
        background-color: #4CAF50;
        color: white;
    }

    </style>
    """,
    unsafe_allow_html=True
)


# ---------------- TITLE ---------------- #

st.title("📄 Smart PDF Chatbot")

st.write(
    "Upload a PDF and ask questions from the document."
)


# ---------------- FILE UPLOAD ---------------- #

uploaded_file = st.file_uploader(
    "Upload your PDF",
    type="pdf"
)


# ---------------- PROCESS PDF ---------------- #

if uploaded_file is not None:

    # Save uploaded file
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("✅ PDF uploaded successfully!")

    st.info("Chatbot is ready!")

    # User query
    query = st.text_input(
        "Ask a question from the PDF:"
    )

    # Generate answer
    if query:

        with st.spinner("Thinking..."):

            answer, sources = main(
                "temp.pdf",
                query
            )

        # Display answer
        st.subheader("🤖 Answer")

        st.write(answer)

        # Display sources
        st.subheader("📚 Retrieved Chunks")

        for i, doc in enumerate(sources):

            st.markdown(
                f"""
                **Chunk {i+1}:**

                {doc.page_content[:1000]}...
                """
            )