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
from autogen_agentchat.base  import TaskResult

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
    
    user_agent =  UserProxyAgent(
        name="userProxy",
        description="A user proxy that gives feedback",
        input_func=input
    )

    problem_solver_agent = AssistantAgent(
        name="DSA_Problem_solver_Agent",
        model_client=model_client,
        system_message=
        '''
        You are a problem solver Agent that is an expert in solvong DSA problem.
        You will be working with code executer agent to exeute the code.
        You will be given a task and you should.
        At the beginning of your response you have to specify your plan to solve the task.
        then you should give a code in a code block(Python).
        You should write a code in a one code block at a time and then pass it to the code executer agent to execute it.
        Once the code is executed and if the same has been done successfully, you have the results.
        You should explain the code execution result.

        In the end when the code is executed successfully, you have to say the "STOP" to stop the conversation.

        '''
    )

    termination_condtion=TextMentionTermination("STOP")
    team= RoundRobinGroupChat(
        participants=[problem_solver_agent,code_executor_agent,user_agent],
        termination_condition=termination_condtion,
        max_turns=10
    )

    
    try:
        await docker.start()
        task=input("Enter the Task : ")
        
        async for message in team.run_stream(task=task):
            print("==" * 20)
            if isinstance(message, TextMessage):
                # Agent-to-agent conversation
                print(f"{message.source}: {message.content}")
            elif isinstance(message, TaskResult):
                # Final result after termination
                print("Conversation finished ✅")
                print("Final Result:", message.stop_reason)
                if hasattr(message, "metrics"):
                    print("Metrics:", message.metrics)
            else:
                print("Other message type:", message)
            print("==" * 20)

    except Exception as e:
        print(f"Error: {e}")
    
    finally:
        await docker.stop()

asyncio.run(main())
