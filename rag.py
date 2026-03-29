import numpy as np
import faiss
import warnings
from sentence_transformers import SentenceTransformer
from transformers import pipeline, AutoTokenizer

warnings.filterwarnings("ignore")

# ------------------------------
# 1. Configuration & Models
# ------------------------------
EMBED_MODEL_NAME = "all-MiniLM-L6-v2"
LLM_MODEL_NAME = "google/flan-t5-base"

# Load Models
embed_model = SentenceTransformer(EMBED_MODEL_NAME)
tokenizer = AutoTokenizer.from_pretrained(f"sentence-transformers/{EMBED_MODEL_NAME}")

qa_pipeline = pipeline(
    "text2text-generation",
    model=LLM_MODEL_NAME,
    model_kwargs={"repetition_penalty": 1.2}
)

# ------------------------------
# 2. Advanced Token-based Chunking
# ------------------------------
def split_text_by_tokens(text, chunk_size=800, overlap=150):
    tokens = tokenizer.encode(text, add_special_tokens=False)
    chunks = []

    for i in range(0, len(tokens), chunk_size - overlap):
        chunk_tokens = tokens[i : i + chunk_size]
        chunk_text = tokenizer.decode(chunk_tokens, skip_special_tokens=True)

        # Filter noise
        if len(chunk_text.split()) > 50:
            chunks.append(chunk_text.strip())

    return chunks

# ------------------------------
# 3. Vector Database (FAISS)
# ------------------------------
def create_index(text_chunks):
    embeddings = embed_model.encode(
        text_chunks,
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    dimension = embeddings.shape[1]
    index = faiss.IndexFlatIP(dimension)
    index.add(embeddings)

    return index

# ------------------------------
# 4. Retrieval Logic (Improved Ranking)
# ------------------------------
def retrieve(query, text_chunks, index, top_k=5):
    query_embedding = embed_model.encode(
        [query],
        convert_to_numpy=True,
        normalize_embeddings=True
    ).astype("float32")

    distances, indices = index.search(query_embedding, top_k)

    scored_results = list(zip(indices[0], distances[0]))
    scored_results = sorted(scored_results, key=lambda x: x[1], reverse=True)

    results = []
    seen = set()

    for idx, score in scored_results:
        if idx == -1:
            continue

        chunk = text_chunks[idx]

        if chunk not in seen:
            seen.add(chunk)

            # Filter noisy chunks
            digit_ratio = sum(c.isdigit() for c in chunk) / len(chunk)

            if digit_ratio < 0.2 and "copyright" not in chunk.lower():
                results.append(chunk)

    return results[:5]

# ------------------------------
# 5. RAG Generation (STRONG PROMPT)
# ------------------------------
def generate_answer(question, contexts):
    context_str = "\n\n".join(contexts)

    prompt = f"""
You are an expert AI research assistant.

Answer the question using ONLY the context below.

Your answer MUST:
- Be detailed and well explained
- Explain concepts step-by-step
- If multiple items are mentioned, explain each separately
- Include simple examples
- Be easy to understand

Answer format:

1. Main Answer
- Explanation

2. Key Details
- Point-wise explanation

3. Conclusion

Context:
{context_str}

Question:
{question}

Detailed Answer:
"""

    result = qa_pipeline(
        prompt,
        max_new_tokens=300,
        do_sample=False,
        temperature=0.0
    )

    return result[0]["generated_text"].strip()

# ------------------------------
# 6. Optional Expansion Layer 🔥
# ------------------------------
def expand_answer(answer):
    expand_prompt = f"""
Expand this answer with more clarity, examples, and better explanation:

{answer}
"""

    result = qa_pipeline(
        expand_prompt,
        max_new_tokens=200,
        do_sample=False
    )

    return result[0]["generated_text"].strip()

# ------------------------------
# 7. Main Execution Function
# ------------------------------
def run_assistant(raw_text, user_query):
    print("Processing document...")

    chunks = split_text_by_tokens(raw_text)
    index = create_index(chunks)

    print("Retrieving and generating...")

    contexts = retrieve(user_query, chunks, index)

    answer = generate_answer(user_query, contexts)

    # Optional: Expand answer (can disable if slow)
    final_answer = expand_answer(answer)

    return {
        "answer": final_answer,
        "sources": contexts
    }