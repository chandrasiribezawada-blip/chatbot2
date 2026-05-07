import streamlit as st
from chat import main

st.set_page_config(page_title="Smart PDF Chatbot", layout="wide")
st.markdown(
    """
    <style>
    .main{
        background-color: #f2b1b1;
        color: #666;
    }
    .stTextInput input{
        border-radius: 10px;
    }
    </style>
    """, unsafe_allow_html=True)

st.title(" Smart PDF Chatbot")
st.write("Upload a PDF and ask questions!")


uploaded_file = st.file_uploader("Upload your PDF", type="pdf")

if uploaded_file:
    with open("temp.pdf", "wb") as f:
        f.write(uploaded_file.read())

    st.success("PDF uploaded successfully!")
    st.info("Chatbot is ready!")

    query = st.text_input("Ask a question:")

    if query:
        with st.spinner("Thinking..."):
            answer, sources = main("temp.pdf", query)

        st.subheader(" Answer")
        st.write(answer)

        st.subheader(" Sources")
        for doc in sources:
            st.write(doc.page_content[:200] + "...")