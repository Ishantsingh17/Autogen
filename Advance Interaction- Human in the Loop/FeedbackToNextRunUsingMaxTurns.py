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

load_dotenv()

model_client = OpenAIChatCompletionClient(
    base_url="https://api.groq.com/openai/v1",
    model="gemma2-9b-it",
    api_key=os.environ.get("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": False,
        "json_output": False,
        "family": "unknown",
        "structured_output": False, 
    },
)

# We will provide feedback after the 1st run is completed, no userProxy is needed here
# There are two ways to acheive this:-
# 1.Maximum number of turns
# 2.Termination condition 
# we will see the first condtion here

narrator=AssistantAgent(
    name="Narrator",
    model_client=model_client
)
hero=AssistantAgent(
    name="Hero",
    model_client=model_client
)
guide=AssistantAgent(
    name="guide",
    model_client=model_client
)

team=RoundRobinGroupChat(
    participants=[narrator,hero,guide],
    max_turns=1
)

async def main():
    task="Write a 3 part story about the mysterious forest,keep it less than 50 words."
    while True:
        stream=team.run_stream(task=task)
        await Console(stream)

        feedback=input('Please provide your feedback,type "exit" to stop')

        if(feedback.lower().strip()=="exit"):
            break

        task=feedback

asyncio.run(main())






