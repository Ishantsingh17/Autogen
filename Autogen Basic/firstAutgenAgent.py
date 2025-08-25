import os
import asyncio
import pprint
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_core.models import UserMessage
from autogen_ext.models.openai import OpenAIChatCompletionClient

load_dotenv()

async def main():
   
    model_client = OpenAIChatCompletionClient(
        model="gemini-1.5-flash-8b", 
        api_key=os.environ.get("GEMINI_API_KEY"),
    )

    Assistant = AssistantAgent(name="Jarvis",model_client=model_client)

    result = await Assistant.run(task="tell me the fun fact about space.")

    print(result.messages[-1].content)

if __name__ == "__main__":
    asyncio.run(main())