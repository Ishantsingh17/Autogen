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
#Two ways we can use the User proxy or human feedback , first is:-
#During our team's run:- run or run_stream()
#Once the team run terminate:- feedback token for the next run()

#Providing Feedback during a run
assistant=AssistantAgent(
    name="Assistant",
    model_client=model_client,
    system_message="You are a helpful assitant.",
)

user_proxy_agent=UserProxyAgent(
    name="UserProxy",
    description="A proxy agent that represents the user.",
    input_func=input
)

termination = TextMentionTermination('APPROVE')

team=RoundRobinGroupChat(
    participants=[assistant,user_proxy_agent],
    termination_condition=termination
)

stream = team.run_stream(task="Write a 4 line poem about the ocean")

async def main():
    await Console(stream)

asyncio.run(main())

