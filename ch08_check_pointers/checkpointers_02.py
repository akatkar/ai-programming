import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

        self.agent = create_agent(model=self.llm, tools=[
        ], system_prompt='Give short answers', checkpointer=InMemorySaver())

    def invoke(self, user_input):
        # We added InMemorySaver instead of using message history

        config = {
            'configurable': {'thread_id': 'session_1'}
        }

        response = self.agent.invoke(
            {'messages': [HumanMessage(content=user_input)]}, config=config)

        return response['messages'][-1].content

    def chat_loop(self):
        print("Welcome to the Agent chat! Type 'exit' to quit.")
        while True:
            user_input = input("You: ")
            if user_input.lower() == "exit":
                print("Exiting the chat. Goodbye!")
                break

            response = self.invoke(user_input)
            print(f"Agent: {response}")


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
