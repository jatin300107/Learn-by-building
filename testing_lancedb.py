from google import genai
import lancedb
import os

client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

def embed(text):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents=text
    )
    return result.embeddings[0].values


texts = """Retrieval-augmented generation was introduced as a way to combine the flexibility of large language models with the accuracy of external knowledge sources. Before this approach existed, language models could only rely on facts they had memorized during training, which meant their knowledge became outdated the moment training finished. Any information published after that point was simply invisible to the model.

The core idea behind retrieval-augmented generation is to search an external knowledge base at the moment a question is asked, retrieve the most relevant pieces of text, and then hand those pieces to the language model as additional context. The reason this approach works better than relying on memorized knowledge is that it separates two different jobs: finding the right information and reasoning about that information. A model no longer has to store every fact it might ever need. It only has to be good at reading whatever facts are handed to it.

This separation creates a new failure mode, however. If the retrieval step returns the wrong passages, or misses the one passage that actually contains the answer, the language model will confidently generate a response based on irrelevant or incomplete context. This is why the quality of the retrieval step often matters more than the size or capability of the language model doing the final generation. A brilliant model given the wrong context will still produce a wrong answer.

Chunking strategy is one of the most common places where retrieval quality breaks down in practice. Splitting documents into pieces that are too large causes each piece to blend multiple unrelated ideas together, which weakens the precision of the resulting embeddings. Splitting documents into pieces that are too small strips away the surrounding context a sentence needs to be understood correctly. Finding the right balance is usually done through experimentation on real queries rather than through a formula."""


def chunk_text(chunk_size=50, overlap=20):
    words = texts.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
    return chunks


chunks = chunk_text(100, 30)

# --- LanceDB replaces your manual embeddings list + cosine similarity loop ---

db = lancedb.connect("./rag_lancedb")

data = [
    {"id": idx, "text": chunk, "vector": embed(chunk)}
    for idx, chunk in enumerate(chunks)
]
print("got embeddings")

table = db.create_table("rag_chunks", data=data, mode="overwrite")

query = "what happens when retrieval fails"
embedded_query = embed(query)

results = table.search(embedded_query).limit(3).to_pandas()
# results has columns: id, text, vector, _distance — sorted by similarity already


def build_context(results_df, overlap=30):
    sorted_rows = results_df.sort_values("id").to_dict("records")
    merged = sorted_rows[0]["text"]
    for i in range(1, len(sorted_rows)):
        prev_idx = sorted_rows[i - 1]["id"]
        curr_idx, curr_text = sorted_rows[i]["id"], sorted_rows[i]["text"]
        if curr_idx == prev_idx + 1:
            words = curr_text.split()
            merged += " " + " ".join(words[overlap:])
        else:
            merged += "\n\n" + curr_text
    return merged


context = build_context(results)
print(context)

response = client.interactions.create(
    model="gemini-3.5-flash",
    input=query,
    system_instruction=f"answer the user query based only on the context {context}"
)
print(response.output_text)