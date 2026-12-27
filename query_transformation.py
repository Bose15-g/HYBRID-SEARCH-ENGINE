import ollama

def rewrite_query(original_query):

    prompt = f"""
    You are an AI search query optimization assistant.

    Rewrite the user's question into a clear,
    specific search query.

    Rules:
    1. Preserve the original meaning.
    2. Remove ambiguity.
    3. Add relevant context when appropriate.
    4. Do not answer the question.
    5. Return only the rewritten query.

    Original Query:
    {original_query}
    """

    response = ollama.chat(
        model="llama3.2:3b",
        messages=[
            {
                "role": "user",
                "content": prompt
            }
        ]
    )

    return response["message"]["content"].strip()


if __name__ == "__main__":

    query = input("Enter your query: ")

    transformed_query = rewrite_query(query)

    print("\nOriginal Query:")
    print(query)

    print("\nTransformed Query:")
    print(transformed_query)