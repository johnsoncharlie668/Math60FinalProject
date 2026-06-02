import sys
import json
import time
import os
from google import genai
from google.genai import types

# Initialize client and configuration
# Ensure your paid API key is set in your environment variables, or replace below
client = genai.Client(api_key="#")

config = types.GenerateContentConfig(
    system_instruction="Keep your answers to an average of 200-300 words, strictly ranging from 1 to 4 paragraphs. Be informative and objective.",
    temperature=0.7,
)

NUM_STEPS = 10
starting_topics = [
    "History_of_cryptography", "Artificial_general_intelligence", "Genetic_engineering",
    "Virtual_reality", "Search_for_extraterrestrial_intelligence", "Quantum_mechanics",
    "Black_hole", "Human_microbiome", "Terraforming_of_Mars", "Linguistic_relativity",
    "Industrial_Revolution", "Free_will", "Game_theory", "Crowd_psychology", "Space_Race",
    "Buddhism", "Evolution_of_morality", "Silk_Road", "Climate_change", "History_of_money",
    "Speculative_fiction", "Fall_of_the_Western_Roman_Empire", "Sacral_architecture",
    "Printing_press", "Magna_Carta"
]

master_trajectory_log = []
master_filename = "all_trajectories_master.json"
print(f"File path: {os.path.abspath(master_filename)}")

# --- RESUME LOGIC: LOAD EXISTING DATA & IDENTIFY COMPLETED TOPICS ---
completed_topics = set()
if os.path.exists(master_filename):
    try:
        with open(master_filename, "r") as f:
            master_trajectory_log = json.load(f)

        # Identify which topics already have completed steps in the file
        for log in master_trajectory_log:
            if log.get("step") == NUM_STEPS:
                completed_topics.add(log.get("starting_topic"))

        print(f"\n[SUCCESS] Loaded {len(master_trajectory_log)} existing turns.")
        print(f"Found {len(completed_topics)} fully completed topics: {list(completed_topics)}\n")
    except Exception as e:
        print(f"\n[ERROR] Could not read existing master file: {e}. Starting fresh.")
# -------------------------------------------------------------------

for starting_topic in starting_topics:
    # SKIP CHECK: If this topic was marked as complete, skip the entire loop iteration
    if starting_topic in completed_topics:
        print(f"Skipping '{starting_topic}' (Already completed).")
        continue

    print(f"\n=========================================")
    print(f"=== Session Started: {starting_topic} ===")
    print(f"=========================================")
    print("Commands: /undo | /review | /restart | /exit\n")

    # Initialize a completely fresh chat session per topic
    chat = client.chats.create(model="gemini-3-flash-preview", config=config)

    step = 1
    while step <= NUM_STEPS:
        user_prompt = input(f"Step {step}/{NUM_STEPS} (You): ").strip()

        if not user_prompt:
            print("Prompt cannot be empty.")
            continue

        if user_prompt.lower() == '/exit':
            sys.exit(f"\nExiting entire data collection script cleanly. Progress saved in {master_filename}.")

        if user_prompt.lower() == '/restart':
            print(f"\nWiping session. Restarting {starting_topic} from Step 1...\n")
            chat = client.chats.create(model="gemini-3-flash-preview", config=config)
            # Remove any partial logs for this specific topic before restarting
            master_trajectory_log = [log for log in master_trajectory_log if
                                     log.get("starting_topic") != starting_topic]
            step = 1
            continue

        if user_prompt.lower() == '/review':
            current_topic_logs = [log for log in master_trajectory_log if log.get("starting_topic") == starting_topic]
            print(f"\n--- Current Trajectory Review ({len(current_topic_logs)} turns) ---")
            for log in current_topic_logs:
                print(f"[Step {log['step']}]")
                print(f" You: {log['human_text']}")
                print(f" AI: {log['ai_text'][:100]}...\n")
            print("-" * 50)
            continue

        if user_prompt.lower() == '/undo':
            if step == 1:
                print("Nothing to undo! You are at the first step.")
            else:
                master_trajectory_log.pop()
                chat.history.pop()  # Pop AI response
                chat.history.pop()  # Pop User prompt
                step -= 1
                print(f"Undone! Returned to Step {step}.")
            continue

        # --- STANDARD GENERATION FLOW ---
        print(f"\nAI: ", end="")
        try:
            response_stream = chat.send_message_stream(user_prompt)

            full_ai_text = ""
            for chunk in response_stream:
                print(chunk.text, end="", flush=True)
                full_ai_text += chunk.text
            print("\n")

            master_trajectory_log.append({
                "starting_topic": starting_topic,
                "step": step,
                "human_text": user_prompt,
                "ai_text": full_ai_text,
                "timestamp": time.time()
            })

            print("-" * 80)
            step += 1

        except Exception as e:
            print(f"\nAPI Error encountered: {e}. Try re-sending your prompt.")

    # Save immediately after completing a single topic loop
    if master_trajectory_log:
        with open(master_filename, "w") as f:
            json.dump(master_trajectory_log, f, indent=4)
        print(f"\n[CHECKPOINT] Appended {starting_topic} and saved to {master_filename}\n")

print(f"\nAll 25 topics completed successfully! Your dataset is fully populated in {master_filename}.")

