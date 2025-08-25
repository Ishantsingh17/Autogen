import os
import asyncio
from unittest import result
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.messages import TextMessage
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import ExternalTermination
from autogen_core import CancellationToken, _cancellation_token
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.conditions import HandoffTermination
from autogen_agentchat.base import Handoff
from autogen_core.tools import FunctionTool
from autogen_ext.tools.http import HttpTool

load_dotenv()

model_client = OpenAIChatCompletionClient(
    base_url="https://api.groq.com/openai/v1",
    model="gemma2-9b-it",
    api_key=os.environ.get("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": True,
        "json_output": False,
        "family": "unknown",
        "structured_output": False, 
    },
)

# Define the JSON schema for the cat fact API response
schema = {
    "type": "object",
    "properties": {
        "fact": {
            "type": "string",
            "description": "A random cat fact"
        },
        "length": {
            "type": "integer",
            "description": "Length of the cat fact"
        }
    },
    "required": ["fact", "length"],
}

# Create the HttpTool instance
http_tool = HttpTool(
    name="cat_facts_api",
    description="get a cool cat fact",
    scheme="https",
    host="catfact.ninja",
    port=443,
    path="/fact",
    method="GET",
    return_type="json",
    json_schema=schema
)

# Create an AssistantAgent with the HttpTool
agent = AssistantAgent(
    name="CatFactsAgent",
    model_client=model_client,
    system_message='You are a helpful assistant that can provide cat facts using the cat_facts_api tool. Give the result with summary',
    tools=[http_tool],
    reflect_on_tool_use=True
)

# Define the main asynchronous function
async def main():
    result = await agent.run(task='Give me a random cat fact')
    print(result.messages)

# Run the main function
if (__name__ == "__main__"):
    asyncio.run(main())
