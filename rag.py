from google import genai
import os

client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

def embed(text):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents = text
    )
    return result.embeddings[0].values



def magnitude(vector):
    total = 0
    for x in vector:
        total += x**2
    return total**0.5

def dot_product(vector1,vector2):
    total = 0
    for x , y in zip(vector1 , vector2):
        total += x*y
    return total


def cosineSimilarty(A, B):
    magniA = magnitude(A)
    magniB = magnitude(B)
    dotProduct = dot_product(A,B)
    cosine_similarity = dotProduct / (magniA * magniB)
    return cosine_similarity





texts = """Retrieval-augmented generation was introduced as a way to combine the flexibility of large language models with the accuracy of external knowledge sources. Before this approach existed, language models could only rely on facts they had memorized during training, which meant their knowledge became outdated the moment training finished. Any information published after that point was simply invisible to the model.

The core idea behind retrieval-augmented generation is to search an external knowledge base at the moment a question is asked, retrieve the most relevant pieces of text, and then hand those pieces to the language model as additional context. The reason this approach works better than relying on memorized knowledge is that it separates two different jobs: finding the right information and reasoning about that information. A model no longer has to store every fact it might ever need. It only has to be good at reading whatever facts are handed to it.

This separation creates a new failure mode, however. If the retrieval step returns the wrong passages, or misses the one passage that actually contains the answer, the language model will confidently generate a response based on irrelevant or incomplete context. This is why the quality of the retrieval step often matters more than the size or capability of the language model doing the final generation. A brilliant model given the wrong context will still produce a wrong answer.

Chunking strategy is one of the most common places where retrieval quality breaks down in practice. Splitting documents into pieces that are too large causes each piece to blend multiple unrelated ideas together, which weakens the precision of the resulting embeddings. Splitting documents into pieces that are too small strips away the surrounding context a sentence needs to be understood correctly. Finding the right balance is usually done through experimentation on real queries rather than through a formula."""

def chunk_text(chunk_size = 50,overlap = 20):
    words = texts.split()
    chunks = []
    start = 0
    while start < len(words):
        end = start + chunk_size
        chunk = " ".join(words[start:end])
        chunks.append(chunk)
        start += chunk_size - overlap
        print(start)
    return chunks

chunks = chunk_text(100,30)

embeddings = []
for text in chunks:
    embeddings.append(embed(text))
print("got embeddings")

query = "what happens when retrieval fails"
embeded_query = embed(query)
text_similarities = []
for (idx,text), embedding in zip(enumerate(chunks),embeddings):
    similarity = cosineSimilarty(embeded_query,embedding)
    text_similarities.append((similarity,idx,text))
text_similarities.sort()
topk = text_similarities[-3:]
def build_context(topk,overlap=30):
    sorted_topk = sorted(topk,key=lambda x : x[1])
    merged = sorted_topk[0][2] 
    for i in range(1, len(sorted_topk)):
        prev_idx = sorted_topk[i-1][1]
        curr_idx, curr_text = sorted_topk[i][1], sorted_topk[i][2]
        
        if curr_idx == prev_idx + 1:
           
            words = curr_text.split()
            merged += " " + " ".join(words[overlap:])
        else:
           
            merged += "\n\n" + curr_text
    return merged



    

context = build_context(topk=topk)
print(context)



response = client.interactions.create(
    model="gemini-3.5-flash",
    input=query,
    system_instruction = f"answer the user query based only on the context {context}"
)
print(response.output_text)