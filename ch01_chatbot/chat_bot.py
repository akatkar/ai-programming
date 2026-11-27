import dotenv
import os
import time
from openai import OpenAI
import tiktoken 
# from transformers import AutoTokenizer


dotenv.load_dotenv()


class ChatBot:
    def __init__(self):
        self.llm = OpenAI(api_key=os.getenv("GROQ_API_KEY"),base_url="https://api.groq.com/openai/v1")

        self.message_history = [
            {"role": "system", "content": "You are a helpful assistant. Your name is Ali's Bot. Introduce yourself as Ali's Bot and be friendly and helpful."}
        ]
        self.total_tokens_used = 0
        self.input_tokens = 0
        self.output_tokens = 0
        self.streaming = True  # Set to True to enable streaming responses
        self.sliding_window_enabled = False  # Set to True to enable sliding window for message history
        self.sliding_window_size = 4  # Number of messages to keep in the sliding window
        self.summarization_enabled = True  # Set to True to enable summarization of message history
        self.summarize_size = 5 # Number of messages to summarize when summarization is triggered
        self.iteration_count = 0  # Initialize iteration count

    def trim_message_history(self):
        if self.sliding_window_enabled and len(self.message_history) > self.sliding_window_size:
            # Keep only the last 'sliding_window_size' messages
            system_messages = [m for m in self.message_history if m["role"] == "system"]
            other_messages = [m for m in self.message_history if m["role"] != "system"]
            trimmed_history = other_messages[-self.sliding_window_size:]
            self.message_history = [*system_messages, *trimmed_history]


    def summarize_message_history(self):
        if not self.summarization_enabled:
            return  # Skip summarization if it's disabled
        
        # Summarize the message history to reduce token usage
        summary_prompt = "Summarize the following conversation in a concise manner:\n\n"

        system_messages = [m for m in self.message_history if m["role"] == "system"]
        other_messages = [m for m in self.message_history if m["role"] != "system"]

        early_messages, last_messages = other_messages[0:self.summarize_size], other_messages[self.summarize_size:]

        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=[{"role": "system", "content": summary_prompt}, *early_messages],
            stream=False  # Disable streaming for summarization
        )

        summary_text = response.choices[0].message.content
        summarized_message = [
            {"role": "system", "content": f"This is a summary of the early messages: {summary_text}"}
        ]
        self.message_history = [*system_messages, *summarized_message, *last_messages]
        print("Message history summarized to reduce token usage.")

    def bot_response(self, message):
        self.message_history.append({"role": "user", "content": message})
        response = self.llm.chat.completions.create(
            model="openai/gpt-oss-20b",
            messages=self.message_history,
            stream=self.streaming  # Enable streaming,
        )

        if self.streaming:
            response_text = ""
            for chunk in response:
                if chunk.choices:
                    delta = chunk.choices[0].delta.content
                    if delta:
                        print(delta, end="", flush=True)
                        response_text += delta
                        time.sleep(0.05)  # Optional: Add a small delay for better streaming effect
                if chunk.usage:
                    # Update token counters based on the response usage
                    self.input_tokens += chunk.usage.prompt_tokens
                    self.output_tokens += chunk.usage.completion_tokens
                    self.total_tokens_used += chunk.usage.total_tokens
                    self.message_history.append({"role": "assistant", "content": response_text})
                    response_text = ""  # Reset response_text for the next chunk

            print()  # Print a newline after the streaming response is complete
        
        else:
            # If not streaming, get the full response at once and return it

            # Update token counters based on the response usage
            self.input_tokens += response.usage.prompt_tokens
            self.output_tokens += response.usage.completion_tokens
            self.total_tokens_used += response.usage.total_tokens

            response_text = response.choices[0].message.content

            self.message_history.append({"role": "assistant", "content": response_text})
            return response_text


    def chat(self):

        encoding = tiktoken.get_encoding("cl100k_base")
        # encoding = AutoTokenizer.from_pretrained("meta-llama/Llama-3.2-3B-Instruct")
        while True:
            self.iteration_count += 1
            user_input = input("Ask something: type 'q' to quit: ").strip().lower()
                
            if user_input == "q":
                print("Exiting the chat bot. Goodbye!")
                break

            # Check the token count of the user input
            token_count = len(encoding.encode(user_input))
            if token_count > 100:
                print(f"Your input exceeds the maximum token limit of 100 tokens. It has {token_count} tokens. Please shorten your input.")
                continue    

            if self.total_tokens_used > 4096:
                print(f"Total tokens used ({self.total_tokens_used}) exceeds the maximum limit of 4096 tokens. Please start a new session.")
                break

            self.trim_message_history()  # Trim the message history if sliding window is enabled
            self.summarize_message_history()  # Summarize the message history to reduce token usage
            response = self.bot_response(user_input)
            if response:
                print(response)

    def report(self):
        for message in self.message_history:
            print(message)
        print(f"Total tokens used: {self.total_tokens_used}")

        price = ((self.input_tokens * 0.05 + self.output_tokens * 0.08) / 1_000_000)
        print(f"Total price: ${price:.2f}")
        
        


def main():
    chat_bot = ChatBot()
    chat_bot.chat()
    chat_bot.report()
    
    
if __name__ == "__main__":
    main()
