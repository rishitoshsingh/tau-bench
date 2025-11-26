import os
from typing import Dict, List, Sequence

from langchain_anthropic import ChatAnthropic
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.rate_limiters import InMemoryRateLimiter
from langchain_core.runnables import RunnableSequence
from langchain_google_genai import ChatGoogleGenerativeAI
from langchain_openai import ChatOpenAI
from pydantic import BaseModel, Field

rate_limiter = InMemoryRateLimiter(
    requests_per_second=0.1,  
    check_every_n_seconds=0.1,
    max_bucket_size=10,
)

llm = None
temperature = float(os.getenv("temperature", "0.1"))
if os.getenv("model_name").startswith("gemini"):
    llm = ChatGoogleGenerativeAI(
            model=os.getenv("model_name"),
            temperature=temperature,
            max_tokens=None,
            timeout=None,
            max_retries=2,
            rate_limiter=rate_limiter,
        )
elif os.getenv("model_name").startswith("gpt"):
    llm = ChatOpenAI(
            model_name=os.getenv("model_name"),
            temperature=temperature,
            max_retries=2,
            rate_limiter=rate_limiter,
        )
elif os.getenv("model_name").startswith("claude"):
    llm = ChatAnthropic(
            model_name=os.getenv("model_name"),
            temperature=temperature,
            max_retries=2,
            rate_limiter=rate_limiter,
        )

class IsNeighbourResponse(BaseModel):
    answer: List[bool] = Field(..., description="a list of boolean values indicating whether each candidate function can be neighbour of the target function or not. True, if they can be neighbours, False otherwise.")
    reason: List[str] = Field(..., description="a list of single line reasoning for each candidate function on why it is or isn't a neighbour of the target function.")
model = llm.with_structured_output(IsNeighbourResponse)

system_prompt = """
You will be given a target API function and a list of candidate API function. Your task is to determine which candidate functions can be considered a 'neighbour' of the target function based on their input and output relationships. The candidate function is a neighbour of the target function if any of the following conditions are met:
1) The output of the target API is the premise of executing the candidate function. For example, the output of fileexists(’file.txt’) API determines whether we can call downloadfile(’file.txt’).
2) The output of the target API is exactly the input parameters of the candidate function. For example, when calculating the area of a circle, the function getradius(obj) is the source node and calculate(radius) is the target node.
3) The output of the target API is partial input parameters of the candidate function. For example, when posting something to social media, one might first get the content. In this case, the content = getcontent(’file.txt’) is the source node and posting(content, id, tags) is the target node.

Also, the target API itself should not be considered its own neighbour. For example, if the target API is get_id, there should not be a get_id function considered as its neighbour.
You will be provided with a list of candidate functions and a target function which is taken from the same candidate pool. 
Your task is to analyze each candidate function against the target function based on the criteria mentioned above and return a list of boolean values indicating whether each candidate function is a neighbour of the target function.

"""

system_prompt  = """
You are an expert software engineer who can analyze API functions and determine relationships between them. Your task is to identify which candidate functions are related to a given target function based on their input-output relationships.
You will be provided with a target function and a list of candidate functions. Your job is to determine which candidate functions can be considered 'neighbours' of the target function meaning the candidate function can be called in a sceneario based on the following criteria:
1) The output of the target function is used as input to the candidate function.
2) The output of the target function is part of the input to the candidate function.
3) The output of the target function directly influences the execution of the candidate function.

The functions given will be part of a customer service automation system. Analyze the function signatures and descriptions carefully to determine the relationships. Some functions can't have incoming edges, like
FindUserByEmail, FindUserByZIP, etc, as they are entry point for the system, and some functions can't have outgoing edges, like TransferToHumanAgent, as the customer was not satisfied by the agent, thus wants to transfer to a human.

Your output will be used to build a graph of function relationships, which will be used to generate random customer service scenarios. You need to give me: 
1) list of boolean values indicating whether each candidate function is a neighbour of the target function based on the criteria mentioned above.
2) list of detailed reasoning for each candidate function on why it is or isn't a neighbour of the target function, what scenario you thought of while analyzing the functions.

REMBER, that the length of both lists must be equal to the number of candidate functions given, and the order of boolean values and reasoning must correspond to the order of candidate functions provided. And there can't be a self edge, so the target function must not be considered its own neighbour.
"""


user = """
Target Function: {target_function}
Candidate Functions: {candidate_functions}

Now, Identify which candidate functions are neighbours of the Target Function based on the criteria already defined and return the resonse in already given format (list of boolean values and list of detailed reasoning). 

"""

prompt = ChatPromptTemplate.from_messages(
    [
        ("system", system_prompt),
        ("human", user),
    ]
)

neighbour_categorizing_chain: RunnableSequence = prompt | model