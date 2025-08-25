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

def celsius_to_ferhanite(celcius:float)->float:
    """
    Convert celsius to ferhanite temp.

    input:
    celsius:float

    output:
    temprature in ferhaniet:float
    """
    return (celcius*9/5) + 32

agent= AssistantAgent(
    name="temp_agent",
    model_client=model_client,
    tools=[FunctionTool(celsius_to_ferhanite,description="Convert Celsius to ferhaniet")]
)



#There are three types of tools :-
#1.Custom tools :- Your own apps
#2. Inbuilt Tools (default apps of your phone):- SMS
#3. Third Party Tools :- Whatsapp, Youtube


