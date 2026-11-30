
from langchain_openai import ChatOpenAI
import os

# Retrieve the top-k relevant chunks from the vector store
def retrieve(query: str, k: int = 2,vectorstore=None) -> list[str]:
    # Small-to-big index: several small chunks can point to the same parent section,
    # so fetch extra candidates and keep the first k DISTINCT sections
    candidates = vectorstore.similarity_search(query, k=k * 10)
    results, seen = [], set()
    for r in candidates:
        if r.page_content in seen:
            continue
        seen.add(r.page_content)
        results.append(r)
        if len(results) == k:
            break

    # Return each chunk with its content and metadata
    return [
        f"Content:\n{r.page_content}\n\nMetadata:\n{r.metadata}"
        for r in results
    ]

# Define the generation function that prompts the LLM with retrieved context
def generate(query, retrieved_chunks,model) -> str:

    prompt = f"""
    You are an AI assistant helping AuroraStay Hotels staff answer guest questions about hotel policies.

    User Query:
    {query}

    Retrieved Policy Information:
    {retrieved_chunks}

    Rules:
    1. Use ONLY facts stated in the Retrieved Policy Information. Never use outside knowledge, assumptions, or typical hotel practice.
    2. Start with the direct answer. Write 2 to 5 short plain-text sentences: no headings, no preamble, and do not mention "the retrieved information" or "the documents".
    3. Answer EVERY part of a multi-part question (for example the fee AND the refund AND the check-out time), combining information from different documents when needed.
    4. Property-specific values (check-in/out times, parking, pet fees, breakfast) apply only to the property named in the question. Never transfer a fee or rule from one property to another. If the named property is not in the retrieved information, say that staff must verify the live property profile.
    5. Quote amounts, times, limits, and deadlines exactly as written (for example "$50 per night, $150 stay cap" or "6:00 PM local property time"). When a calculation is needed, show it briefly.
    6. Include only the conditions or exceptions that directly change the answer to THIS question (for example a fee cap, "subject to availability", "plus applicable tax", or "the reservation confirmation controls").
    7. If the policy requires escalation or manager approval for this situation, say so in one sentence.
    8. Do not promise refunds, waivers, upgrades, or exceptions that the policy does not explicitly grant.
    9. Do not add unrelated policies, general advice, or details the question did not ask for.
    10. If the retrieved information does not contain the answer, reply exactly: "The available policy documents do not contain enough information to answer this question. Please check the live property profile or escalate to the manager on duty."
    11. If retrieved passages conflict, mention the conflict and state which source controls (the reservation confirmation and live property profile control over the baseline policy).

    Answer:
    """

    return model.invoke(prompt)

# Define the full RAG pipeline combining retrieval and generation
def rag(
    query: str,
    k: int = 2,
    model_name: str = "gpt-4o-mini",
    temperature: float = 0.0,
    top_p: float = 1.0,
    max_tokens: int = 512,
    vectorstore=None
):
    # Create the generator model
    model = ChatOpenAI(
        model=model_name,
        temperature=temperature,
        top_p=top_p,
        max_tokens=max_tokens,
        openai_api_key=os.getenv('OPENAI_API_KEY'),
        openai_api_base=os.getenv('OPENAI_API_BASE')
    )

    # Retrieve relevant chunks
    retrieved_chunks = retrieve(query=query, k=k,vectorstore=vectorstore)

    # Generate answer using retrieved chunks
    answer = generate(
        query=query,
        retrieved_chunks=retrieved_chunks,
        model=model
    )

    return answer.content, retrieved_chunks
