from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.tools import tool
from langchain_core.output_parsers import StrOutputParser

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")

template_prompt = ChatPromptTemplate.from_messages(
    [("system", "you are a helpful assistant"), ("human", "{input}")]
)


@tool
def word_counter(query: str) -> int:
    "this is a word counter tool, it takes the user's query and returns the number of words in it"
    count = len(query.split())
    return count


@tool
def calculator(a: int, b: int, operation: str) -> float:
    """
    this is a calculator tool -  it can add, subtract, multiply and divide.
    example: user says - add 5 and 7
    result: 12
    the operations must be one of 'add', 'subtract', 'divide', 'multiply'
    """
    if operation == "add":
        return a + b
    elif operation == "subtract":
        return a - b
    elif operation == "divide":
        return a / b
    elif operation == "multiply":
        return a * b


tool_registry = {"word_counter": word_counter, "calculator": calculator}

llm_with_tools = llm.bind_tools([word_counter, calculator])

chain = template_prompt | llm_with_tools
chain_with_str_parser = template_prompt | llm_with_tools | StrOutputParser()

print("=" * 25)
print("type 'quit' to exit")
print("=" * 25)

while True:
    user_input = input("You: ")
    if user_input == "quit":
        print("Goodbye!")
        break
    else:
        response = chain.invoke({"input": user_input})
        tool_calls = response.tool_calls
        if tool_calls:
            name = tool_calls[0]["name"]
            args = tool_calls[0]["args"]
            print(tool_registry[name].invoke(args))
        else:
            print(response.content)
