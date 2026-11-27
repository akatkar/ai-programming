import dotenv
import os
from openai import OpenAI

dotenv.load_dotenv()


class SentimentAnalyzer:
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv("GROQ_API_KEY"),
                          base_url="https://api.groq.com/openai/v1")
        self.model = "openai/gpt-oss-20b"
        self.messages = [
            {
                "role": "system",
                "content": "Classify the sentiment of the given text as positive, negative, or neutral. Provide a brief summary of the sentiment."
            },
            {
                "role": "user",
                "content": "I love this product! It's amazing and exceeded my expectations."
            },
            {
                "role": "assistant",
                "content": "sentiment: positive, summary: The user expresses strong satisfaction and enthusiasm for the product, indicating that it exceeded their expectations."
            },
            {
                "role": "user",
                "content": "The product is okay, but it could be better. It's not great, but not terrible either."
            },
            {
                "role": "assistant",
                "content": "sentiment: neutral, summary: The user has a mixed opinion about the product, finding it acceptable but with room for improvement."
            },
            {
                "role": "user",
                "content": "the product is terrible. It didn't work as expected and was a waste of money."
            },
            {
                "role": "assistant",
                "content": "sentiment: negative, summary: The user expresses strong dissatisfaction with the product, indicating it did not meet their expectations and was a poor investment."
            }
        ]

    def analyze_sentiment(self, text):
        response = self.llm.chat.completions.create(
            model=self.model,
            temperature=0.1,
            messages=[*self.messages, {"role": "user", "content": text}],
            stream=False
        )
        return response.choices[0].message.content


def main():
    analyzer = SentimentAnalyzer()
    result = analyzer.analyze_sentiment(
        "I love this product! It's amazing and exceeded my expectations.")
    print("Sentiment Analysis Result:", result)


if __name__ == "__main__":
    main()
