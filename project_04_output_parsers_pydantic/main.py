from dotenv import load_dotenv
from langchain_core.output_parsers import PydanticOutputParser
from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from pydantic import BaseModel, Field
from typing import Literal

load_dotenv()

model = ChatGroq(model="llama-3.3-70b-versatile", temperature=0.2)

template = ChatPromptTemplate.from_messages(
    [
        (
            "system",
            "You are a helpful assistant who's job is to analyze and review any movie description given by the user. Use these instructions to build a response - {instructions}",
        ),
        ("human", "{query}"),
    ]
)


class MovieReview(BaseModel):
    movie_title: str = Field(description="The title of the movie")
    sentiment: Literal["positive", "negative", "mixed"] = Field(
        description="Use one of the three sentiments."
    )
    score: float = Field(description="give a score between 0.0 to 10.0")
    theme: list[str] = Field(
        description="A list of themes the review mentions (e.g. 'cinematography', 'pacing', 'acting') — this should be a Python list of strings"
    )
    summary: str = Field(description="A one-sentence summary of the review")


parser = PydanticOutputParser(pydantic_object=MovieReview)
instructions = parser.get_format_instructions()

query = {
    "query": "Interstellar is a sweeping sci-fi epic set in a dystopian future where a dying Earth, ravaged by crop blights and severe dust storms, is rapidly becoming uninhabitable for humanity. The narrative follows Cooper, a widowed former NASA pilot turned farmer, who stumbles upon a secret, remnants-of-NASA facility run by Professor Brand. Scientists there have discovered a mysterious wormhole near Saturn, leading to a distant galaxy with potentially habitable planets, and they enlist Cooper to lead a desperation-driven mission aboard the spacecraft Endurance. Leaving behind his devastated children—most notably his young daughter Murph, who feels deeply abandoned—Cooper travels through the wormhole alongside a team of scientists to evaluate three potential candidate worlds. As the crew faces the extreme, mind-bending realities of deep space, including severe time dilation near a supermassive black hole where hours on a planet equal decades back on Earth, Cooper watches his children age into adulthood via transmitted video messages. Back on Earth, an adult Murph grows into a brilliant physicist working to solve a gravity equation necessary to launch humanit's exodus, only to realize the mission's leader lied about its viability. Driven by an intense desire to return to his family, Cooper makes a harrowing dive into the black hole itself, entering a higher-dimensional realm where time is a physical dimension. Through this cosmic anomaly, he transmits the crucial scientific data back to a young Murph across time, enabling her to save the human race before he is ultimately rescued and reunited with her in a bittersweet finale where she is an elderly woman on her deathbed.",
    "instructions": instructions,
}


chain = template | model | parser

result = chain.invoke(query)
print(result.movie_title)
print(result.sentiment)
print(result.score)
print(result.theme)
print(result.summary)

print(type(result))
