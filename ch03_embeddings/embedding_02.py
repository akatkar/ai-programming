import dotenv
from sentence_transformers import SentenceTransformer, util


dotenv.load_dotenv()


model = SentenceTransformer("sentence-transformers/all-MiniLM-L6-v2")


def find_closest_sentence(query, sentences):
    query_embedding = model.encode(query)
    sentence_embeddings = model.encode(sentences)

    closest_index = 0
    closest_score = -1
    for index, vector in enumerate(sentence_embeddings):
        similarity = util.cos_sim(vector, query_embedding).item()

        if similarity > closest_score:
            closest_index = index
            closest_score = similarity
    return sentences[closest_index]


def main():
    sentences = [
        "That is a happy person",
        "That is a happy dog",
        "That is a very happy person",
        "Today is a sunny day"
    ]

    query = "I am feeling great today"
    result = find_closest_sentence(query, sentences)
    print("Closest sentence:", result)


if __name__ == "__main__":
    main()
