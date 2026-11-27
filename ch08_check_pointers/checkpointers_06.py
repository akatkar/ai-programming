import dotenv
from langchain_groq import ChatGroq
from langchain.agents import create_agent
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from langgraph.checkpoint.memory import InMemorySaver
from langchain.agents.middleware import SummarizationMiddleware

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

        self.agent = create_agent(
            model=self.llm,
            tools=[],
            system_prompt='Give short answers',
            checkpointer=InMemorySaver(),
            middleware=[SummarizationMiddleware(
                model=self.llm,
                trigger=("tokens", 500),
                keep=("messages", 5)
            )]
        )

        # We will switch between 2 sessions
        self.active_session = 'session_1'

        self.config = {
            'configurable': {'thread_id': self.active_session}
        }

    def invoke(self, user_input):
        response = self.agent.invoke(
            {'messages': [HumanMessage(content=user_input)]}, config=self.config)

        return response['messages'][-1].content

    def chat_loop(self):

        print("Welcome to the Agent chat! Type 'exit' to quit.")
        while True:
            user_input = input(f"[{self.active_session}] You: ")
            if user_input.lower() == "exit":
                print("Exiting the chat. Goodbye!")
                break

            if user_input == 'ch':
                self.active_session = 'session_2' if self.active_session == 'session_1' else 'session_1'
                print(f"switched to {self.active_session}")
                continue

            response = self.invoke(user_input)
            print(f"[{self.active_session}] Agent: {response}")

        state = self.agent.get_state(self.config)
        print(state.values['messages'])


def main():
    agent = Agent()
    agent.chat_loop()


if __name__ == "__main__":
    main()
