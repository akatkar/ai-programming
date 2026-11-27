import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import PromptTemplate

dotenv.load_dotenv()


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.5)

    def chat(self):
        template = '''Dear {user_name}

        Thank you for reaching out to me. I will set an appoinment to further discuss

        Sincerely,
        {brand_name}
        '''
        prompt = PromptTemplate(
            input_variables=['user_name', 'brand_name'], template=template)
        result = prompt.format(user_name='Alex', brand_name='Ali Katkar')
        print(result)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
