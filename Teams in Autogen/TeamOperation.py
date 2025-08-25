import os
import asyncio
from turtle import distance
from unittest import result
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_core.models import UserMessage
from autogen_agentchat.messages import TextMessage,MultiModalMessage
from autogen_core import Image as AGImage
from io import BytesIO
import requests
from PIL import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient

from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

load_dotenv()

model_client = OpenAIChatCompletionClient(
    model="gemini-1.5-flash-8b", 
    api_key=os.environ.get("GEMINI_API_KEY")
)

add_1_agent_first=AssistantAgent(
    name="add_1_agent_first",
    model_client=model_client,
    system_message="Add 1 to the number, First nunbre is 0.give result as output."
)

add_1_agent_second=AssistantAgent(
    name="add_1_agent_second",
    model_client=model_client,
    system_message="Add 1 to the number.give result as output."
)

add_1_agent_third=AssistantAgent(
    name="add_1_agent_third",
    model_client=model_client,
    system_message="Add 1 to the number.give result as output."
)

team=RoundRobinGroupChat(
    [add_1_agent_first,add_1_agent_second,add_1_agent_third],
    max_turns=3
)

async def ope():
    print("--- 1. First Run: Counting from 0 to 3 ---")
    await Console(team.run_stream(task="Start the counting process."))

    print("\n--- 2. Second Run: Testing Team Memory ---")
    # This new task proves the team remembers the previous conversation
    await Console(team.run_stream(task="What was the final number you calculated?"))

    print("\n--- 3. Resetting the Team's Memory ---")
    # reset() is a regular function, so you don't 'await' it.
    # It also doesn't produce output, so it's not wrapped in Console().
    await team.reset()
    print("Team has been reset.")

    print("\n--- 4. Third Run: Verifying Memory is Cleared ---")
    # We ask the same question again. Now, the team has no memory of the first run.
    await Console(team.run_stream(task="What was the final number you calculated?"))

asyncio.run(ope())