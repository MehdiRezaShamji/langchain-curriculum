from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.runnables import RunnableLambda

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")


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


retry_memory = []
count = 0


def retry(input):
    global count
    count += 1
    retry_memory.append(count)
    if count < 3:
        print("Retrying the function")
        raise Exception

    else:
        return "Third retry"


lambda_func = RunnableLambda(retry)
retrying = lambda_func.with_retry(stop_after_attempt=3)
retry_invoke = retrying.invoke("go")


tools = [word_counter, calculator]
agent = create_agent(llm, tools)

print("=" * 25)
print("type 'quit' to exit")
print("=" * 25)

while True:
    user_input = input("You: ")
    if user_input == "quit":
        print("Goodbye!")
        break
    else:
        response = agent.invoke(
            {"messages": [{"role": "user", "content": user_input}]},
            config={
                "run_name": "my_descriptive_run",
                "metadata": {"user_id": "reza"},
            },
        )

        result = response["messages"][-1].content
        print(result)
