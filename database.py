import chromadb

client = chromadb.PersistentClient(
    path="./chroma_db"
)

collection = client.get_or_create_collection(
    name="hybrid_documents"
)


def store_documents(documents, embeddings):

    ids = [f"doc_{i}" for i in range(len(documents))]

    collection.upsert(
        ids=ids,
        documents=documents,
        embeddings=embeddings
    )


def vector_search(query_embedding, top_k=5):

    return collection.query(
        query_embeddings=[query_embedding],
        n_results=top_k
    )