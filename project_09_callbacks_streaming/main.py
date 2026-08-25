from dotenv import load_dotenv
from langchain_groq import ChatGroq
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.callbacks import BaseCallbackHandler

load_dotenv()

llm = ChatGroq(model="openai/gpt-oss-120b")


class MyHandler(BaseCallbackHandler):
    def on_llm_start(self, serialized, prompts, **kwargs):
        print("[LLM] Starting call...")

    def on_llm_end(self, serialized, **kwargs):
        print("[LLM] Done.")

    def on_tool_start(self, serialized, input_str, **kwargs):
        print(f"Tool name: {serialized.get('name')}, Input: {input_str}")

    def on_tool_end(self, output_str, **kwargs):
        print(f"Tool output: {output_str}")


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
        response = agent.stream(
            {"messages": [{"role": "user", "content": user_input}]},
            config={
                "run_name": "my_descriptive_run",
                "metadata": {"user_id": "reza"},
                "callbacks": [MyHandler()],
            },
            stream_mode="messages",
        )

        for item in response:
            chunk = item[0].content
            print(chunk, end="", flush=True)
