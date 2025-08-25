import os
import asyncio
from autogen_agentchat.agents import AssistantAgent, UserProxyAgent
from autogen_agentchat.conditions import TextMentionTermination
from autogen_agentchat.messages import TextMessage
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_core.models import ModelInfo
from autogen_ext.models.openai import OpenAIChatCompletionClient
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

print("Maybe not able to work with API....")
job_position = "Software Engineer"

# AI Interviewer
interviewer = AssistantAgent(
    name="Interviewer",
    model_client=model_client,
    system_message=f"""
    You are a professional interviewer for a {job_position} position.
    Ask one clear question at a time and wait for the candidate (human) to answer.
    Ask exactly 3 questions:
      1. Technical skills & experience
      2. Problem-solving ability
      3. Cultural fit
    After 3 questions, output: TERMINATE
    """
)

# Human Candidate (YOU)
candidate = UserProxyAgent(
    name="Candidate",
    input_func=input
)

# AI Career Coach
career_coach = AssistantAgent(
    name="CareerCoach",
    model_client=model_client,
    system_message=f"""
    You are a career coach specializing in preparing candidates for {job_position} interviews.
    After each candidate response, provide short constructive feedback.
    At the end of the interview, summarize the candidate's performance and suggest improvements.
    """
)

print("Reached before Round Robin")
# Only Interviewer + Coach are in the round robin
team = RoundRobinGroupChat(
    participants=[interviewer,candidate, career_coach],
    termination_condition=TextMentionTermination("TERMINATE"),
    max_turns=15
)

print("reached here...")
stream = team.run_stream(task="Conduct an interview for a Software Engineer position.")

async def main():
    print("inside the main function...")
    await Console(stream)

print("reched at final stage...")
asyncio.run(main())
