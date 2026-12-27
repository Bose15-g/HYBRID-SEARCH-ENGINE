import streamlit as st
from query_transformation import rewrite_query


def main() -> None:
    st.set_page_config(
        page_title="Query Transformation",
        page_icon="🔍",
        layout="centered",
    )

    st.title("🔍 Query Transformation")
    st.write(
        "Transform unclear user queries into clear, "
        "specific search queries using LLMs."
    )

    st.divider()
    st.subheader("Enter Your Query")

    user_query = st.text_area(
        "Original Query",
        placeholder="Example: How does it work?",
        height=120,
    )

    if st.button("Transform Query", type="primary"):
        if user_query.strip():
            with st.spinner("Transforming your query..."):
                try:
                    transformed_query = rewrite_query(user_query)
                    st.success("Query transformed successfully!")

                    st.subheader("Original Query")
                    st.info(user_query)

                    st.subheader("Transformed Query")
                    st.success(transformed_query)

                    st.divider()
                    st.subheader("Transformation Summary")

                    col1, col2 = st.columns(2)
                    with col1:
                        st.metric("Original Characters", len(user_query))
                    with col2:
                        st.metric(
                            "Transformed Characters",
                            len(transformed_query),
                        )
                except Exception as exc:
                    st.error(f"Error: {exc}")
        else:
            st.warning("Please enter a query first.")

    st.divider()
    st.caption("Powered by Ollama + Llama 3.2 | Advanced RAG - Day 17")


app = st.App(main)

if __name__ == "__main__":
    app.run()