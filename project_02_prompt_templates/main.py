from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate, PromptTemplate

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.1)

messages = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant who's job is to help user translate given language - {language}",
        ),
        ("human", "{text}"),
    ]
)


prompt_value = (
    {
        "language": "french",
        "text": "Hello,my name is Mehdi Reza, I am 21 years old, I am an AI enthusiast.",
    },
    {
        "language": "spanish",
        "text": "Hello,my name is Mehdi Reza, I am 21 years old, I am an AI enthusiast.",
    },
    {
        "language": "german",
        "text": "Hello,my name is Mehdi Reza, I am 21 years old, I am an AI enthusiast.",
    },
)

for item in prompt_value:
    loop = messages.invoke(item)
    print(model.invoke(loop))


template = PromptTemplate.from_template(
    "You are a helpful assistant who's job is to give a brief explanation on given topic - {topic}"
)

template_value = (
    {"topic": "How can there be millions of planet in universe?"},
    {"topic": "Why can't we go deep in the ocean and find more fishes?"},
    {"topic": "How did the first human came up with numericals?"},
)

for item in template_value:
    loop = template.invoke(item)
    print(model.invoke(loop))

chain = template | model
