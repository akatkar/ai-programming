import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage


dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )
        self.message_history = [
            SystemMessage("Give short and concise answers. If you don't know the answer, say 'I don't know.'")
        ]

    def invoke(self, user_input):
        # Add the message into the history
        human_message = HumanMessage(user_input)
        self.message_history.append(human_message)

        # Ask to llm with entire message history
        response = self.llm.invoke(self.message_history)

        # Update message history with llm response
        self.message_history.append(AIMessage(response.content))
        return response

    def chat_loop(self):
        print("Welcome to the Agent chat! Type 'exit' to quit.")
        while True:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("Exiting the chat. Goodbye!")
                break
            response = self.invoke(user_input)
            print(f"Agent: {response.content}")


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
