from email import message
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

lazy_agent=AssistantAgent(
    name="lazy_agent",
    model_client=model_client,
    handoffs = [Handoff(target="user", message="Transferring to user")],
    system_message="if you cannot complete the task, just transfer it to user. when done, say 'TERMINATE'"
)

handoff_termination=HandoffTermination('user')
text_termination = TextMentionTermination('TERMINATE')

termination_condition = handoff_termination | text_termination

lazy_agent_team = RoundRobinGroupChat(
    participants=[lazy_agent],
    termination_condition=termination_condition
)
async def main():
    task="Give me the current weather of new york."
    
    await Console(lazy_agent_team.run_stream(task=task))

    feedback="The Weather is sunny in new york."

    await Console(lazy_agent_team.run_stream(task=feedback))


asyncio.run(main())






