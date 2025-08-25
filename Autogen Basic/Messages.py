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

#Simplest type of message - TextMessage

agent=AssistantAgent(
    name="text_agent",
    model_client=model_client,
    system_message="You are a helpful assistant, answer question accurately"
)

async def test_text_message():
    text_msg=TextMessage(content='What is the capital of USA?',source='user')
    result=await agent.run(task=text_msg)
    print(result.messages[-1].content)

async def multi_modal_message():
    response=requests.get('https://picsum.photos/id/237/200/300')
    pil_img=Image.open(BytesIO(response.content))
    ag_image=AGImage(pil_img)

    multi_modal_msg=MultiModalMessage(
        content=['what is the breed of the dog',ag_image],
        source='user'
    )

    result = await agent.run(task=multi_modal_msg)
    print(result.messages[-1].content)

asyncio.run(multi_modal_message())