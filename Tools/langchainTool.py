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

# Check for SERPER_API_KEY
if not os.getenv("SERPER_API_KEY"):
    raise ValueError("SERPER_API_KEY is not set in the .env file.")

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

# --- 2. CREATE AND CONFIGURE THE LANGCHAIN TOOL ---
# Initialize the search tool wrapper
search = GoogleSerperAPIWrapper()

# Create a LangChain Tool object.
# The 'description' is crucial as it tells the LLM when to use this tool.
serper_tool = Tool(
    name="web_search",
    func=search.run,
    description="Useful for finding information about recent events, facts, or any topic on the internet."
)

# --- 3. WRAP THE LANGCHAIN TOOL FOR AUTOGEN ---
# Use the adapter to make the LangChain tool compatible with AutoGen
autogen_tool = LangChainToolAdapter.from_langchain_tool(serper_tool)


# --- 4. CREATE THE AUTOGEN AGENT ---
# The system message guides the agent on how to behave and use its tools.
agent = AssistantAgent(
    name="ResearcherAgent",
    model_client=model_client,
    system_message=(
        "You are a helpful research assistant. "
        "If you don't know the answer to a question because it involves recent events or specific, real-time information, "
        "use the 'web_search' tool to find the answer. "
        "Once you get the search result, provide a clear and concise answer to the user."
    ),
    tools=[autogen_tool], # Pass the adapted tool to the agent
    reflect_on_tool_use=True
)


# --- 5. RUN THE AGENT ---
async def main():
    # A question that requires up-to-date information from the web
    task = "Who won the last Monaco Grand Prix and in what year did it take place?"
    print(f"User Task: {task}\n")
    result = await agent.run(task=task)
    print("\nFinal Result Messages:")
    print(result.messages)

if __name__ == "__main__":
    asyncio.run(main())