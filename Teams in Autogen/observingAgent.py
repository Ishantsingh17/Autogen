import imp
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

load_dotenv()

model_client = OpenAIChatCompletionClient(
    model="gemini-1.5-flash-8b", 
    api_key=os.environ.get("GEMINI_API_KEY")
)

plot_agent=AssistantAgent(
    name="plot_writer",
    model_client=model_client,
    system_message="You create engaging plans for stories. Focus on the Knight's journey"
)

character_agent=AssistantAgent(
    name="character_writer",
    model_client=model_client,
    system_message="You Develop characters. Describe the knight and the dragon in detail, including their motivations and backgrounds"
)

ending_agent=AssistantAgent(
    name="ending_writer",
    model_client=model_client,
    system_message="You write engaging endings. conclude the story with a twist, and in 10 words"
)

team=RoundRobinGroupChat(
    [plot_agent,character_agent,ending_agent],
    max_turns=3
)

from autogen_agentchat.base import TaskResult

async def main():

    async for message in team.run_stream(task='Write a poem on the spring season'):
        if isinstance(message,TaskResult):
            print(f"Stop Reason: {message.stop_reason}")
        else:
            print((message))


asyncio.run(main())