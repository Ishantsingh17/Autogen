#Labrador is a dog
'''{ content:dog
      breed  : Labra  }'''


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

load_dotenv()

from pydantic import BaseModel

class PlanetInfo(BaseModel):
    name:str
    color:str
    distance_miles:int
   
model_client = OpenAIChatCompletionClient(
    model="gemini-1.5-flash-8b", 
    api_key=os.environ.get("GEMINI_API_KEY"),
    response_format=PlanetInfo
)

agent=AssistantAgent(
    name="planet_agent",
    model_client=model_client,
    system_message="You are a helpful assistant that provides information about planets."
)

async def text_structured_output():
    task=TextMessage(content="Give me the details about mars",source="user")
    result=await agent.run(task=task)
    structured_response=result.messages[-1].content
    print(structured_response)

asyncio.run(text_structured_output())




