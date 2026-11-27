import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

        self.messages = [
            SystemMessage("Give short answers")
        ]

        self.agent = create_agent(model=self.llm, tools=[])

    def invoke(self, user_input):
        # Add the message into the history
        human_message = HumanMessage(user_input)
        self.messages.append(human_message)

        # Ask to llm with entire message history
        response = self.agent.invoke({'messages': self.messages})

        # Update message history with llm response
        response_message = response['messages'][-1]
        self.messages.append(response_message)
        # Return only content of response message
        return response_message.content

    def chat_loop(self):
        print("Welcome to the Agent chat! Type 'exit' to quit.")
        while True:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("Exiting the chat. Goodbye!")
                break
            response = self.invoke(user_input)
            print(f"Agent: {self.messages[-1].content}")


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
