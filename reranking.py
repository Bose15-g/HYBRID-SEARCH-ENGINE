from sentence_transformers import CrossEncoder

# Load reranking model
model = CrossEncoder(
    "cross-encoder/ms-marco-MiniLM-L-6-v2"
)

def rerank_documents(query, documents):

    pairs = [
        [query, document]
        for document in documents
    ]

    scores = model.predict(pairs)

    ranked = sorted(
        zip(documents, scores),
        key=lambda x: x[1],
        reverse=True
    )

    return ranked
query = "What is supervised learning?"

documents = [
    "Python is a programming language.",
    "Supervised learning uses labelled data to train models.",
    "Deep learning uses neural networks.",
    "Supervised machine learning learns from labelled examples."
]

results = rerank_documents(query, documents)

for document, score in results:
    print(f"Score: {score:.4f}")
    print(document)
    print()