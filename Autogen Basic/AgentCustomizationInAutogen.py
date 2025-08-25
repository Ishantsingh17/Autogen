import os
import asyncio
import pprint
from unittest import result
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_core.models import UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

   
model_client = OpenAIChatCompletionClient(
    model="gemini-1.5-flash-8b", 
    api_key=os.environ.get("GEMINI_API_KEY"),
)

Assistant = AssistantAgent(
    name="Hisotry_expert",
    model_client=model_client,
    description='A knowledge assistant with expertise in world History',
    system_message='You are a history expert with deep knowledge of world history who explains in a storytelling style,as if narrating a historic novel.Provide detailed and accurate answers about Historical event,figures and timelines')

async def test_history_expert():
    result=await Assistant.run(task="who was the first president of USA?")
    print(result.messages[-1].content)

asyncio.run(test_history_expert())


    
