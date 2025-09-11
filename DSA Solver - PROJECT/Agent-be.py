import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent, CodeExecutorAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core import CancellationToken, code_executor
from autogen_core.models import ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from dotenv import load_dotenv

load_dotenv()
print("project started...")

# Gemini client
model_client = OpenAIChatCompletionClient(
    model="gemini-2.5-flash",
    api_key=os.environ.get("GEMINI_API_KEY"),
    model_info=ModelInfo(
        vision=True,
        function_calling=True,
        json_output=True,
        structured_output=True,
        family="google",
    )
)

async def main():
    docker = DockerCommandLineCodeExecutor(
        work_dir='/tmp',
        timeout=120
    )

    code_executor_agent = CodeExecutorAgent(
        name='CodeExecutorAgent',
        code_executor=docker
    )

    # Code block without indentation
    task = TextMessage(
        content='''Here is some code
```python
print("Hello world")
```''',
        source="user",
    )

    await docker.start()
    try:
        response = await code_executor_agent.on_messages([task], CancellationToken())
        print("Result is:\n", response.chat_message.content)

    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        await docker.stop()

asyncio.run(main())
