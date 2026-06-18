from sentence_transformers import SentenceTransformer

model = SentenceTransformer(
    "all-MiniLM-L6-v2"
)


def create_embedding(text: str):
    vector = model.encode(text)
    return vector.tolist()

def create_embedding(chunks: list[str]):
    vector = model.encode(chunks)
    return vector.tolist()