import imp
import os
import asyncio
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

   
model_client = OpenAIChatCompletionClient(
    model="gemini-1.5-flash-8b", 
    api_key=os.environ.get("GEMINI_API_KEY"),
)

def web_search(query:str)->str:
    """Find information on the web"""
    return "test test"


agent=AssistantAgent(
    name="text_agent",
    model_client=model_client,
    tools=[web_search],
    system_message="Use tool to solve the task"
)

from autogen_core import CancellationToken

async def assistant_run()->None:
    response=await agent.on_messages(
        messages=[TextMessage(content='Find information on test',source="User",)],
        cancellation_token=CancellationToken()
    )

    print(response.inner_messages)
    print("\n\n\n\n")
    print(response.chat_message)    


from autogen_agentchat.ui import Console

async def assistant_run_stream()-> None:
    await Console(
        agent.on_messages_stream(
            messages=[TextMessage(content="Find information on test",source="User")],
            cancellation_token=CancellationToken()
        ),
        output_stats=True # Enable stats printing
    )

asyncio.run(assistant_run_stream())