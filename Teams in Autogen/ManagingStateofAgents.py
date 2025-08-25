import os
import asyncio
from re import A
from unittest import result
from autogen_agentchat.agents import AssistantAgent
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
        "structured_output": False, # Added to remove the UserWarning
    },
)

assistant = AssistantAgent(
    name="Assistant",
    model_client=model_client,
    system_message="You are a helpful assistant who can answer questions and provide information on a wide range of data."
)

async def main():
    response = await assistant.on_messages(
        [TextMessage(content="Can you help me with the travel Itinerary of france from may to june?Keep it under 30 words.",source="user")],
        cancellation_token=CancellationToken()
    )

    #print(response.chat_message)
    agent_state=await assistant.save_state()
    #print(agent_state)
    new_assistant = AssistantAgent(
        name="New_Assistant",
        model_client=model_client,
        system_message="You are a helpful assistant."
    )
    await new_assistant.load_state(agent_state)
    print("State loaded into new agent.\n")


    
    print("--- 4. Asking the new agent about the previous conversation ---")
    follow_up_response_stream = await new_assistant.on_messages(
        [TextMessage(content="Based on our last conversation, what country were we just discussing?", source="user")],
        cancellation_token=CancellationToken()
    )
    print(follow_up_response_stream.chat_message.content)


asyncio.run(main())




