import os
import asyncio
from typing import Text
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent, CodeExecutorAgent
from autogen_agentchat.conditions import TextMentionTermination,MaxMessageTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat, SelectorGroupChat
from autogen_agentchat.ui import Console
from autogen_core import CancellationToken, code_executor
from autogen_core.models import ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_ext.code_executors.docker import DockerCommandLineCodeExecutor
from dotenv import load_dotenv
from autogen_agentchat.base  import TaskResult

from autogen_core.tools import FunctionTool

load_dotenv()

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

planning_agent = AssistantAgent(
    name='PlanningAgent',
    description='An agent for planning tasks,this agent should be the first to engage when given a new task',
    model_client=model_client,
    system_message='''
    You are a planning Agent.
    Your job is to break down complex task into smaller, manageable subtasks.
    Your team members are:
        WebSearchAgent : Searches for Information
        DataAnalystAgent : Performs Calculations
    
    You only plan and delegates task - you do not execute them yourself.

    when assigning tasks, use the below format:
    1.<agent> : <task>

    After all the tasks are completed, summarize the findings and end with "TERMINATE"

    '''
) 

def search_web_tool(query:str)-> str:
    # Simulate a web search
    if "2006-2007" in query:
        return """Here are the total points scored by Miami Heat players in the 2006-2007 season:
        Udonis Haslem: 844 points
        Dwayne Wade: 1397 points
        James Posey: 550 points
        ...
        """
    elif "2007-2008" in query:
        return "The number of total rebounds for Dwayne Wade in the Miami Heat season 2007-2008 is 214."
    elif "2008-2009" in query:
        return "The number of total rebounds for Dwayne Wade in the Miami Heat season 2008-2009 is 398."
    return "No data found."


web_search_agent=AssistantAgent(
    name="WebSearchAgent",
    description="An Agent for searching the web for information",
    model_client=model_client,
    tools=[search_web_tool],
    system_message=
    '''
    You are a web search agent.
    Your only tool is is search_web_tool - use it to find the information you need.

    you make only one search call at a time.
    
    Once you have the results, you never do calculations or data analysis on them.
    '''

)

def percentage_change_tool(start:float, end:float) -> float:
    # Calculate percentage change
    if start == 0:
        return 0
    return ((end - start) / start) * 100


data_analyst_agent = AssistantAgent(
    name="DataAnalystAgent",
    description="An Agent for performing the calculations and data analysis",
    model_client=model_client,
    tools=[percentage_change_tool],
    system_message=
    """
    You are a Data Analyst Agent.
    Given the task you ahve been assigned, you should analyze the data and provide results using the tools provided.

    If you have not seen the data , ask for it.
    """

)

# TERMINATION CONDITION

text_mention_termination = TextMentionTermination("TERMINATE")
max_message_termination = MaxMessageTermination(max_messages=20)

combined_termination = text_mention_termination | max_message_termination

selector_prompt = '''
Select an agent to perform the task.

{roles}

Current conversation history :
{history}

Read the above conversation, then select an agent from {participants} to perform the next task.
Make sure the planning agent has assigned task before other agents start working.
Only Select one agent.
'''

# NOTES :---------------------
'''
Try not to overload the selector prompt with too much information.


selector_prompt (str, optional) – The prompt template to use for selecting the next speaker. 

Available fields: ‘{roles}’, ‘{participants}’, and ‘{history}’. 
1. {participants} is the names of candidates for selection. The format is [“<name1>”, “<name2>”, …]. 
2. {roles} is a newline-separated list of names and descriptions of the candidate agents. The format for each line is: “<name> : <description>”. 

3. {history} is the conversation history formatted as a double newline separated of names and message content. The format for each message is: “<name> : <message content>”.
'''
#----------------------------------------

selector_team = SelectorGroupChat(
    participants=[planning_agent, web_search_agent, data_analyst_agent],
    model_client=model_client,
    termination_condition=combined_termination,
    selector_prompt=selector_prompt,
    allow_repeated_speaker=True
) 

task = "Who was the Miami Heat player with the highest point in the 2006-2007 season, and what was the percentage change in his total rebounds between the 2007-2008 and 2008-2009 seasons?"

async def main():
    await Console(selector_team.run_stream(task=task))

asyncio.run(main())






