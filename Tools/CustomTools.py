import os
import asyncio
from unittest import result
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.messages import TextMessage
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import ExternalTermination
from autogen_core import CancellationToken, _cancellation_token
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.conditions import HandoffTermination
from autogen_agentchat.base import Handoff
from autogen_core.tools import FunctionTool

load_dotenv()

model_client = OpenAIChatCompletionClient(
    base_url="https://api.groq.com/openai/v1",
    model="gemma2-9b-it",
    api_key=os.environ.get("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "family": "unknown",
        "structured_output": False, 
    },
)

def randomNumber(text:str)->str:

    """
    input 
    text : str

    output : str
   Random Number
    """
    return "Random Number is 10"

agent = AssistantAgent(
    name="reverse_agent",
    model_client=model_client,
    tools=[FunctionTool(randomNumber,description="Gives a random number")],
    system_message="You are a helpful assistant that can reverse the string. There is a tool called randomNumber tool that can be used if necessary.and give the output and summarize the output",
    reflect_on_tool_use=False # if it is True it will help us to summarize the output else even with the prompt it will not summarize the output
)

async def reverse():
    task="Hello, How are you?"
    result=await agent.run(task=task)
    print(result.messages[-1].content)

asyncio.run(reverse())

