#Perfect for tasks where one agent can handle everything but we want a team like-control.
import os
import asyncio
from unittest import result
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import ExternalTermination
from autogen_core import CancellationToken, _cancellation_token
from autogen_agentchat.conditions import TextMentionTermination

load_dotenv()

model_client = OpenAIChatCompletionClient(
    base_url="https://api.groq.com/openai/v1",
    model="gemma2-9b-it",
    api_key=os.environ.get("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": False,
        "json_output": False,
        "family": "unknown",
        "structured_output": False, # Added to remove the UserWarning
    },
)

""" Why use a single Agent team?
    1.Consistency: Termination conditions,logging,observing
    2.Scalibility: We can add more agents as our use case expands without rewriting logic
    3.Control : Feaures like obervers or cancellation work seamlessly."""

poet = AssistantAgent(
    name="solo_poet",
    model_client=model_client,
    system_message="You are a poet. Write a short poem on Moon and end with 'MOONLIGHT FADES'."
)

termination=TextMentionTermination('MOONLIGHT FADES')

team=RoundRobinGroupChat(
    participants=[poet],
    termination_condition=termination
)

async def test_single_agent():
    task= TextMessage(content="write a short poem in Moon",source="user")
    result=await team.run(task=task)
    for message in result.messages:
        print(f"{message.source}: {message.content}")

asyncio.run(test_single_agent())
