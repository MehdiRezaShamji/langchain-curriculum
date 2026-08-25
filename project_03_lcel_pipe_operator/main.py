from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant who's job is to help user translate given language - {language}",
        ),
        ("human", "{text}"),
    ]
)

prompt_value = {
    "language": "french",
    "text": "Hello,my name is Mehdi Reza, I am 21 years old, I am an AI enthusiast.",
}

chain = template | model
for item in prompt_value:
    print(chain.invoke(item))

chain = template | model
print(chain.batch(prompt_value))

chain = template | model
for item in chain.stream(prompt_value):
    print(item.content, end="", flush=True)

chain = template | model | StrOutputParser()
result = chain.invoke(prompt_value)
print(type(result))
