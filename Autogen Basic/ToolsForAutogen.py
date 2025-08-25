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

### NOTE:- without tools agent can only chat, with tools agent can act.

def get_weather(city:str)->str:   #:str->str is the hint required by the Autogen
    """
    Fetches the weather for a given city.
    This is a placeholder function and should be replaced with actual weather fetching logic.
    For example, you could use a weather API to get real-time data.
    :param city: Name of the city to fetch weather for.
    :return : Weather information as a string
    """
    return f"The weather in {city} is sunny with a high of 25 degree C"

assistant=AssistantAgent(
    name="Weather_Assistant",
    model_client=model_client,
    system_message="You are a weather assistant, use the get_weather tool when asked about the weather in a city",
    tools=[get_weather]
)

async def test_weather_tool():
    result=await assistant.run(task="what is the weather of New York?")
    print(result.messages[-1].content)

asyncio.run(test_weather_tool())