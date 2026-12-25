import streamlit as st

from chunking import recursive_chunking
from embeddings import generate_embeddings
from database import store_documents
from hybrid_search import hybrid_search

st.set_page_config(page_title="Hybrid Search Engine")

st.title("Advanced Hybrid Search Engine")

document = st.text_area(
    "Enter your document",
    height=250
)

if st.button("Process Document"):

    if document.strip():

        chunks = recursive_chunking(document)

        embeddings = generate_embeddings(chunks)

        store_documents(chunks, embeddings)

        st.success(
            f"Successfully stored {len(chunks)} chunks!"
        )

query = st.text_input("Enter your search query")

if st.button("Search"):

    if query.strip():

        results = hybrid_search(query)

        st.subheader("Hybrid Search Results")

        for result in results:

            st.write(result["document"])

            st.caption(
                f"RRF Score: {result['score']:.5f}"
            )

            st.divider()