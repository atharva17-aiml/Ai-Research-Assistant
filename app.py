import streamlit as st
from pdf_utils import extract_text_from_pdf
from rag import split_text_by_tokens, create_index, retrieve, generate_answer

st.set_page_config(page_title="AI Research Assistant", page_icon="📚")

st.title("📚 AI Research Assistant")
st.write("Upload a research paper and ask questions about it.")

uploaded_file = st.file_uploader("Upload Research Paper", type="pdf")

if uploaded_file:

    with st.spinner("Processing paper..."):

        # extract cleaned text from pdf_utils
        text = extract_text_from_pdf(uploaded_file)

        # remove table of contents artifact
        text = text.replace("Contents", "")

        # limit extremely large papers
        text = text[:30000]

        # remove references section
        if "references" in text.lower():
            text = text[:text.lower().find("references")]

        chunks = split_text_by_tokens(text)

    @st.cache_resource
    def build_index(chunks):
        return create_index(chunks)

    index = build_index(tuple(chunks))

    st.success("Paper Processed Successfully!")

    question = st.text_input("Ask something about the paper")

    if question:

        with st.spinner("Analyzing paper..."):

            contexts = retrieve(question, chunks, index)
            answer = generate_answer(question, contexts)

        st.write("### 🤖 AI Answer")
        st.markdown(answer)

        st.caption(f"Using {len(contexts)} relevant sections")

        st.write("### 📄 Source Sections")

        for i, c in enumerate(contexts):
            with st.expander(f"Source {i+1}"):
                st.write(c)

st.write("### 💡 Try asking:")
st.write("- Explain this in simple terms")
st.write("- Give real-world examples")
st.write("- Compare methods")