from langchain_community.document_loaders import TextLoader
from langchain_huggingface import HuggingFaceEmbeddings
from langchain_community.vectorstores import Chroma
from langchain_core.runnables import RunnablePassthrough
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.output_parsers import StrOutputParser
from langchain_text_splitters import RecursiveCharacterTextSplitter
from dotenv import load_dotenv

load_dotenv()

with open("AI.txt", "w", encoding="utf-8") as f:
    f.write(
        """Artificial intelligence (AI) is the simulation of human intelligence by machines.
The term was coined by John McCarthy in 1956 at the Dartmouth Conference.
AI systems are designed to perform tasks that typically require human intelligence.
These tasks include visual perception, speech recognition, decision-making, and language translation.

Machine learning is a subset of AI that allows systems to learn from data.
Instead of being explicitly programmed, machine learning models improve through experience.
Deep learning is a further subset that uses neural networks with many layers.
Neural networks are inspired by the structure of the human brain.

Natural language processing (NLP) is a branch of AI focused on human language.
NLP allows computers to read, understand, and generate human language.
Large language models like GPT are trained on vast amounts of text data.
These models can generate coherent and contextually relevant text.

Computer vision is another major branch of AI.
It enables machines to interpret and understand visual information from the world.
Applications include facial recognition, object detection, and medical imaging.

AI is being used across many industries including healthcare, finance, and education.
In healthcare, AI helps diagnose diseases and discover new drugs.
In finance, AI detects fraud and automates trading decisions.
The future of AI holds great promise but also raises important ethical questions.
"""
    )

llm = ChatGroq(model="openai/gpt-oss-120b")
document = TextLoader("AI.txt", encoding="utf-8").load()
splitter = RecursiveCharacterTextSplitter(chunk_size=200, chunk_overlap=40)
chunks = splitter.split_documents(document)
embeddings = HuggingFaceEmbeddings(model_name="all-MiniLM-L6-v2")
store = Chroma.from_documents(chunks, embeddings)
retriever = store.as_retriever(search_kwargs={"k": 3})


def format_docs(retriever):
    content_list = []
    for item in retriever:
        content = item.page_content
        content_list.append(content)
    result = "\n\n".join(content_list)
    return result


docs = {"context": retriever | format_docs, "question": RunnablePassthrough()}

prompt = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant who only job is to answer provided question and context, you will not answer any other question if the context is not provided or if the context has less infomation, you will not invent answer if you dont have the answer for the question.",
        ),
        ("human", "Here is the question:{question} and the context:{context}"),
    ]
)

chain = docs | prompt | llm | StrOutputParser()

print(chain.invoke("What is the capital of France?"))
