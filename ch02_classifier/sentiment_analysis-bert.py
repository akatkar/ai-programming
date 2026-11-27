import dotenv
import os
from transformers import pipeline

dotenv.load_dotenv()


class SentimentAnalyzer:
    def __init__(self):
        self.classifier = pipeline(
            "zero-shot-classification", "typeform/distilbert-base-uncased-mnli")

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
        labels = ["positive", "negative", "neutral"]

        ressult = self.classifier(text, candidate_labels=labels)

        return ressult


def main():
    analyzer = SentimentAnalyzer()
    result = analyzer.analyze_sentiment(
        "the movie was fantastic! I loved the plot and the characters were well-developed.")
    print("Sentiment Analysis Result:", result)


if __name__ == "__main__":
    main()
