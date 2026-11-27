import dotenv
from langchain_groq import ChatGroq
from langchain_core.messages import SystemMessage, HumanMessage, AIMessage
from langchain_core.prompts import ChatPromptTemplate, MessagesPlaceholder
from pydantic import BaseModel, Field

dotenv.load_dotenv()


class User(BaseModel):
    name: str = Field(description='the name of the user')
    age: int = Field(description='the age of the user'),
    companies: list[str] = Field(
        description='the companies associated of the user')
    net_worth: str = Field(description='the net worth of the user')


class Agent:
    def __init__(self):
        self.llm = ChatGroq(model="openai/gpt-oss-20b", temperature=0.1)

    def chat(self):
        structured_llm = self.llm.with_structured_output(
            User, method='json_schema')
        text = """Elon Reeve Musk (d. 28 Haziran 1971, Pretoria, Güney Afrika), iş adamı, mühendis, endüstriyel tasarımcı, teknoloji girişimcisi ve insanseverdir.[1][2][3][4][5] Elon Musk, eski Amerika Birleşik Devletleri Hükûmet Verimliliği Bakanı, SpaceX uzay şirketinin kurucusu, CEO'su ve mühendislik ile tasarım ofislerinin şefi;[6] erken yatırımcı,[7][not 1] Tesla otomotiv şirketinin CEO'su ve ürün mimarı,[10][11] X Corp.'un sahibi, yönetim kurulu başkanı ve CTO'su, The Boring Company ve XAI şirketinin kurucusu,[12] Neuralink, Starlink ile OpenAI'nin kurucu ortağı ve ayrıca ilk eş başkanıdır.[13] Doğduğu yer olan Güney Afrika Cumhuriyeti dışında, Kanada ve ABD vatandaşıdır[14] ve yirmi yaşında göç ettiği ABD'de yaşamaktadır. Musk, Haziran 2026'da SpaceX'in halka arz edilmesinin ardından servetinin 1,1 trilyon dolara ulaşmasıyla tarihin ilk dolar trilyoneri olmuştur.[15][16][17]


"""
        response = structured_llm.invoke(text)
        print(response)


def main():
    agent = Agent()
    agent.chat()


if __name__ == "__main__":
    main()
