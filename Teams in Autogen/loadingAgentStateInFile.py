import os
import asyncio
import json
from autogen_agentchat.agents import AssistantAgent
from autogen_agentchat.messages import TextMessage
from dotenv import load_dotenv
from autogen_ext.models.openai import OpenAIChatCompletionClient
from autogen_core import CancellationToken

load_dotenv()

# Define a constant for our save file name
STATE_FILE = "agent_state.json"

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

async def main():
    
    #try:
        # --- PART 1: First Conversation and Saving to File ---
      
        assistant = AssistantAgent(name="Assistant", model_client=model_client,system_message="You are a helpful assistant")

        

        # Have the first agent answer a question
        response=await assistant.on_messages(
            [TextMessage(content="Can you help me with a travel itinerary for France from May to June? Keep it under 30 words.", source="user")],
            cancellation_token=CancellationToken()
        )
        
        print(response.chat_message.content)

        # Save the agent's state (memory) into a variable
        agent_state = await assistant.save_state()

        # Write the state to a JSON file
        with open(STATE_FILE, "w") as f:
            json.dump(agent_state, f, indent=4)
        print(f"State saved to '{STATE_FILE}'.\n")


        # --- PART 2: Loading from File and Continuing ---
        print("--- 2. Creating a new agent and loading state from file... ---")
        new_assistant = AssistantAgent(name="New_Assistant", model_client=model_client)

        # Read the state from the JSON file
        with open(STATE_FILE, "r") as f:
            loaded_state = json.load(f)

        # Load the state into the new agent
        await new_assistant.load_state(loaded_state)
        print("State loaded into new agent.\n")


        # --- PART 3: Test the New Agent's Memory ---
        print("--- 3. Asking the new agent about the previous conversation ---")
        response_stream = await new_assistant.on_messages(
            [TextMessage(content="Based on our last conversation, what country were we just discussing?", source="user")],
            cancellation_token=CancellationToken()
        )
        
        print(response_stream.chat_message.content)
    #Commenting this to see the agemt_state.json file in the directory
    # finally:
    #     # This is good practice to clean up the save file after the script runs
    #     if os.path.exists(STATE_FILE):
    #         os.remove(STATE_FILE)
    #         print(f"\nCleaned up '{STATE_FILE}'.")


asyncio.run(main())