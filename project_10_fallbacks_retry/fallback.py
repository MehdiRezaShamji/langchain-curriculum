from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.runnables import RunnableLambda

load_dotenv()

llm = ChatGroq(model="openai/gpt-osses-1203050b")
llm_with_fallback_model = ChatGroq(model="openai/gpt-oss-120b")

prompt = ChatPromptTemplate.from_messages(
    [("system", "You are a helpful assistant"), ("human", "{input}")]
)

llm_with_fallback = llm.with_fallbacks([llm_with_fallback_model])

user_input = {"input": "Hi, What does being an AI mean"}

chain = prompt | llm_with_fallback

print(chain.invoke(user_input).content)
