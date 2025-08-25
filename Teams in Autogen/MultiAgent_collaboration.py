#Single Agent - same as the assistant we made in the Basic Part, we will see the difference bwtween the Multi Agent and the Singlw Agent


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

agent=AssistantAgent(
    name="writer_agent",
    model_client=model_client,
    system_message="You a story writer, write the story about the Knight's and the dragon."
)

async def singleStoryWriter():
    task=TextMessage(content="Write the story of 500 words.",source="user")
    result=await agent.run(task=task)
    print(result.messages[-1].content)

#asyncio.run(singleStoryWriter())

#MULTI AGENT TEAM APPROACH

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
    system_message="You write engaging endings. conclude the story with a twist."
)

team=RoundRobinGroupChat(
    [plot_agent,character_agent,ending_agent],
    max_turns=3
)

async def test_team():
    task=TextMessage(content="Write a short story about a brave knight and a dragon. Keep it up to 500 words.",source="user")
    result=await team.run(task=task)
    # print(result.messages[-1].source)
    # print(result.messages[-1].content)  #It will proint the content of the last agent which is the ending_agent

    for each_agent_message in result.messages:
        print(f'{each_agent_message.source}:{each_agent_message.content}')

asyncio.run(test_team())


