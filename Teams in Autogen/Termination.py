import os
import asyncio
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_core.models import UserMessage
from autogen_agentchat.messages import TextMessage,MultiModalMessage
from autogen_core import Image as AGImage
from io import BytesIO
import requests
from PIL import Image
from autogen_ext.models.openai import OpenAIChatCompletionClient

from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console

load_dotenv()

from autogen_ext.models.openai import OpenAIChatCompletionClient

model_client = OpenAIChatCompletionClient(
    base_url="https://api.groq.com/openai/v1",
    model="gemma2-9b-it",
    api_key=os.environ.get("GROQ_API_KEY"),
    model_info={
        "vision": False,
        "function_calling": False,
        "json_output": False,
        "family": "unknown",
    },
)


add_1_agent_first=AssistantAgent(
    name="add_1_agent_first",
    model_client=model_client,
    system_message="Add 1 to the number, First nunbre is 0.give result as output."
)

add_1_agent_second=AssistantAgent(
    name="add_1_agent_second",
    model_client=model_client,
    system_message="Add 1 to the number.give result as output."
)

add_1_agent_third=AssistantAgent(
    name="add_1_agent_third",
    model_client=model_client,
    system_message="Add 1 to the number.give result as output."
)

from autogen_agentchat.conditions import MaxMessageTermination
max_termination=MaxMessageTermination(5)
team=RoundRobinGroupChat(
    [add_1_agent_first,add_1_agent_second,add_1_agent_third],
    termination_condition=max_termination
)

agent1 = AssistantAgent(
    name="story_writer",
    model_client=model_client,
    system_message="""You are a story writer. Give a story about a brave knight, keeping it short (no more than 40 words).
You will receive feedback from a critic. Incorporate the feedback into the story.
If the critic's message contains the phrase 'THE END', the story is finished. In that case, your response must also contain 'THE END'."""
)

agent2 = AssistantAgent(
    name="story_critic",
    model_client=model_client,
    system_message="""Continue the story and critique it with feedback. Keep it short and no more than 40 words.
If the story feels complete, provide your final feedback and then, on a new line, write the single phrase 'THE END'."""
)

from autogen_agentchat.conditions import TextMentionTermination
text_msg_termination=TextMentionTermination('THE END') 

#Let's try to combine the Termination
combine_termination=MaxMessageTermination(5) & TextMentionTermination('THE END') # we can use & and | what ever we want accordingly
teamWithTextTermination=RoundRobinGroupChat(
    [agent1,agent2],
    termination_condition=combine_termination
)

async def main():
    await Console(teamWithTextTermination.run_stream(task="Write a story about a brave knight"))

asyncio.run(main())