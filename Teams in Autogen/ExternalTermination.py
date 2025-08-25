import os
import asyncio
from autogen_agentchat.agents import AssistantAgent
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_agentchat.teams import RoundRobinGroupChat
from autogen_agentchat.ui import Console
from autogen_agentchat.conditions import ExternalTermination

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

agent1 = AssistantAgent(
    name="story_writer",
    model_client=model_client,
    system_message="""You are a story writer. Give a story about a brave knight, keeping it short (no more than 40 words).
You will receive feedback from a critic. Incorporate the feedback into the story."""
)

agent2 = AssistantAgent(
    name="story_critic",
    model_client=model_client,
    system_message="""Continue the story and critique it with feedback. Keep it short and no more than 40 words."""
)

# 1. Create the termination signal object (the "referee").
external_termination = ExternalTermination()

team = RoundRobinGroupChat(
    [agent1, agent2],
    termination_condition=external_termination
)

async def main():
    print("Starting agent team. It will be stopped externally in 5 seconds.")

    # 2. Create a task for the agent team to run in the background.
    agent_task = asyncio.create_task(
        Console(team.run_stream(task="Write a story about a brave knight."))
    )

    # 3. Simulate an external event (e.g., waiting for a user to click a button).
    # Here, we'll just wait for 5 seconds.
    await asyncio.sleep(5)

    # 4. "Blow the whistle" - Tell the team to stop.
    print("\n--- [EXTERNAL] Time's up! Terminating the agent team... ---")
    external_termination.set()

    # 5. Wait for the agent team to finish gracefully.
    await agent_task
    print("\n--- Agent team has been terminated. ---")

# Use a single asyncio.run() to start your main function
asyncio.run(main())
"""The agents are not called after .set(). They start running in the background the moment you call asyncio.create_task(). The final await agent_task is for waiting for them to clean up and shut down gracefully after you've told them to stop.

Let's use a cooking analogy.

## The Flow of the Program (Making Pasta and Sauce 🍝)
Imagine your async def main() function is you in a kitchen.

agent_task = asyncio.create_task(...) This is like putting a big pot of water on the stove to boil for pasta. You turn on the burner and walk away. The water starts heating up in the background. You don't stand there watching it. agent_task is now your reference to that "pot of boiling water."

await asyncio.sleep(5) While the pasta water is boiling in the background (your agents are chatting), you start doing something else. You spend 5 seconds chopping vegetables for the sauce. The two things—boiling water and chopping vegetables—are happening concurrently.

external_termination.set() 🛑

After 5 seconds, you decide it's time to stop the pasta. You reach over and turn off the burner under the pot. This doesn't magically make the pot disappear; it just sends the "stop heating" signal. The water will slowly stop bubbling.

await agent_task ✅

This is the crucial step you asked about. Even though you turned off the burner, you need to wait for the pot to finish its process (stop bubbling, maybe drain the pasta). This line tells your main function: "Pause here and wait for the pasta-making task to shut down completely and cleanly before you leave the kitchen."

## In Summary
asyncio.create_task() STARTS the agents in the background.

await asyncio.sleep() lets the background task run while the main function waits.

external_termination.set() SENDS a "stop" signal to the background task.

await agent_task WAITS for the background task to acknowledge the signal and finish gracefully.

Without await agent_task, your main function might end and exit the entire script while the agent team is still in the middle of shutting down, which could cause errors.

"""