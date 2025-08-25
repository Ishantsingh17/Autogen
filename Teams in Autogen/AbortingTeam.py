import os
import asyncio
from unittest import result
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import ExternalTermination
from autogen_core import CancellationToken, _cancellation_token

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
        "structured_output": False, # Added to remove the UserWarning
    },
)

agent1 = AssistantAgent(
    name="story_writer",
    model_client=model_client,
    system_message="""You are a story writer. Give a story about a brave knight, keeping it short (no more than 40 words).
You will receive feedback from a critic. Incorporate the feedback into the story."""
)

agent2 = AssistantAgent(
    name="story_critic",
    model_client=model_client,
    system_message="""Continue the story and critique it with feedback. Keep it short and no more than 40 words."""
)

# 1. Create the termination signal object (the "referee").
external_termination = ExternalTermination()

team = RoundRobinGroupChat(
    [agent1, agent2],
    termination_condition=external_termination
)

cancellation_token=CancellationToken()

async def main():

    agent_task = asyncio.create_task(
        Console(team.run_stream(task="give me the story about the lion atmost 40 words.",cancellation_token=cancellation_token))
    )

    await asyncio.sleep(2)
    cancellation_token.cancel()

    try:
        result=await agent_task
    except asyncio.CancelledError:
        print("Task was Cancelled")

# Use a single asyncio.run() to start your main function
asyncio.run(main())