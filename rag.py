from google import genai
import os

client = genai.Client(api_key=os.getenv('GEMINI_API_KEY'))

def embed(text):
    result = client.models.embed_content(
        model="gemini-embedding-2",
        contents = text
    )
    return result.embeddings[0].values

texts = ["hii , i am jatin" , "i really love coding and building meaningful software application" , "currently i am focusing ai and its applications"]
embeddings = []
for text in texts:
    embeddings.append(embed(text))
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


query = "who am i "
embeded_query = embed(query)
text_similarities = []
for text , embedding in zip(texts,embeddings):
    similarity = cosineSimilarty(embeded_query,embedding)
    text_similarities.append((similarity,text))

text_similarities.sort()
context = text_similarities[-1][1]
gemini_input = {"query" : query , "context" : text_similarities[-1][1]}

response = client.interactions.create(
    model="gemini-3.7-flash",
    input=query,
    system_instruction = f"answer the user query based only on the context {context}"
)
print(response.output_text)