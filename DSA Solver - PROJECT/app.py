import streamlit as st
import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent, CodeExecutorAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_core import CancellationToken, code_executor
from autogen_core.models import ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from dotenv import load_dotenv
from autogen_agentchat.base  import TaskResult

load_dotenv()

st.set_page_config(layout="wide", page_title="DSA Solver", page_icon="🤖")

async def solve_dsa_problem(task, output_container):
    with output_container.container():
        # Gemini client
        model_client = OpenAIChatCompletionClient(
            model="gemini-2.5-pro",
            api_key=os.environ.get("GEMINI_API_KEY"),
            model_info=ModelInfo(
                vision=True,
                function_calling=True,
                json_output=True,
                structured_output=True,
                family="google",
            )
        )

        docker = DockerCommandLineCodeExecutor(
            work_dir='/tmp',
            timeout=120
        )

        code_executor_agent = CodeExecutorAgent(
            name='CodeExecutorAgent',
            code_executor=docker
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
            You need to ask the User proxy for any feedback or doubt.
            You need to explain the user proxy input in an easy language.

            In the end when the code is executed successfully, you have to say the "STOP" to stop the conversation.

            '''
        )

        termination_condtion=TextMentionTermination("STOP")
        team= RoundRobinGroupChat(
            participants=[problem_solver_agent,code_executor_agent],
            termination_condition=termination_condtion,
            max_turns=10
        )

        try:
            await docker.start()
            
            async for message in team.run_stream(task=task):
                if isinstance(message, TextMessage):
                    with st.chat_message(message.source):
                        st.markdown(message.content)
                elif isinstance(message, TaskResult):
                    with st.chat_message("system"):
                        st.markdown("Conversation finished ✅")
                else:
                    with st.chat_message("system"):
                        st.write(message)

        except Exception as e:
            st.error(f"Error: {e}")
        
        finally:
            await docker.stop()

            
st.title("AlgoGenie - 🤖 DSA Problem Solver")
st.markdown("Enter a DSA problem below and our team of AI agents will solve it for you.")

task = st.text_area("Enter your DSA problem here:", height=150)

if st.button("Solve Problem"):
    if task:
        st.markdown("---")
        st.subheader("Solution:")
        output_container = st.empty()
        asyncio.run(solve_dsa_problem(task, output_container))
    else:
        st.warning("Please enter a DSA problem.")
