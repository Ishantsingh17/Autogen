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

lazy_agent=AssistantAgent(
    name="lazy_agent",
    model_client=model_client,
    system_message="Give the answer of question asked.If you cannot complete the task, just say 'TERMINATE' and please provide the reason"
)

text_termination=TextMentionTermination('TERMINATE')

lazy_agent_team=RoundRobinGroupChat(
    participants=[lazy_agent],
    termination_condition=text_termination,
    max_turns=2
)
async def main():
    task="Give me the current weather of new york."
    while True:
        stream=lazy_agent_team.run_stream(task=task)
        await Console(stream)

        feedback=input('Please provide your feedback,type "exit" to stop')

        if(feedback.lower().strip()=="exit"):
            break

        task=feedback

asyncio.run(main())

