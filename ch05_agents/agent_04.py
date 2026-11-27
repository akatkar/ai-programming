import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain.agents import create_agent
from langchain_tavily import TavilySearch


dotenv.load_dotenv()


def get_weather(city: str) -> dict:
    '''get the current weather for a city
    Arg:
        city: the name of the city
    '''
    return {"city": city, "weather": "sunny, 22C"}


search_tool = TavilySearch(max_results=1)


class Agent:
    def __init__(self):
        self.llm = ChatGroq(
            model="openai/gpt-oss-20b",
            temperature=0.5,
        )
        self.message_history = [
            SystemMessage(
                "Give short and concise answers, use the provided tools whenever needed")
        ]
        self.agent = create_agent(
            model=self.llm,
            tools=[get_weather, search_tool]
        )

    def invoke(self, user_input):
        # Add the message into the history
        human_message = HumanMessage(user_input)
        self.message_history.append(human_message)

        # Ask to llm with entire message history
        response = self.agent.invoke({'messages': self.message_history})

        # Update message history with llm response
        self.message_history.append(response['messages'][-1])
        return response

    def chat_loop(self):
        print("Welcome to the Agent chat! Type 'exit' to quit.")
        while True:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("Exiting the chat. Goodbye!")
                break
            response = self.invoke(user_input)
            print(f"Agent: {self.message_history[-1].content}")


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
