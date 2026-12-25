from rank_bm25 import BM25Okapi

from database import collection, vector_search
from embeddings import generate_embeddings


def hybrid_search(query, top_k=5):

    # Get all stored documents
    data = collection.get()

    documents = data["documents"]
    ids = data["ids"]

    if not documents:
        return []

    # BM25 keyword search
    tokenized_docs = [
        doc.lower().split()
        for doc in documents
    ]

    bm25 = BM25Okapi(tokenized_docs)

    query_tokens = query.lower().split()

    keyword_scores = bm25.get_scores(query_tokens)

    keyword_ranking = sorted(
        range(len(documents)),
        key=lambda i: keyword_scores[i],
        reverse=True
    )[:top_k]

    # Vector search
    query_embedding = generate_embeddings([query])[0]

    vector_results = vector_search(
        query_embedding,
        top_k=top_k
    )

    vector_ids = vector_results["ids"][0]

    # Reciprocal Rank Fusion
    rrf_scores = {}

    k = 60

    for rank, index in enumerate(keyword_ranking):
        doc_id = ids[index]

        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank + 1)
        )

    for rank, doc_id in enumerate(vector_ids):
        rrf_scores[doc_id] = (
            rrf_scores.get(doc_id, 0)
            + 1 / (k + rank + 1)
        )

    # Sort by combined score
    ranked_ids = sorted(
        rrf_scores,
        key=rrf_scores.get,
        reverse=True
    )[:top_k]

    document_map = dict(zip(ids, documents))

    return [
        {
            "id": doc_id,
            "document": document_map[doc_id],
            "score": rrf_scores[doc_id]
        }
        for doc_id in ranked_ids
    ]