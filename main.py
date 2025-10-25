"""
Main entry point for the voice assistant application.

This module integrates:
- Speech-to-text transcription with keyword detection
- LLM-based response generation using Llama
- Text-to-speech output
"""

# Standard library imports
import torch

# Third-party imports
from transformers import pipeline, AutoTokenizer, AutoModelForCausalLM

# Local imports - Speech recognition
from speechtotext import (
    transcribe_audio,
    calibrate_silence_threshold,
    SILENCE_DURATION,
    SILENCE_THRESHOLD,
    FRAME_RATE,
    CHUNK_SIZE,
    CHANNELS,
    SAMPLE_WIDTH,
    MODEL_PATH
)

import texttospeech

text = transcribe_audio()
model_name = "Qwen/Qwen3-0.6B"

# load the tokenizer and the model
tokenizer = AutoTokenizer.from_pretrained(model_name)
model = AutoModelForCausalLM.from_pretrained(
    model_name,
    torch_dtype="auto",
    device_map="auto"
)

# prepare the model input
prompt = text 
messages = [
    {"role": "user", "content": prompt,
    "role": "assistant", "content": "no emojis please in the response"
    }
]
text = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True,
    enable_thinking=False # Switches between thinking and non-thinking modes. Default is True.
)
model_inputs = tokenizer([text], return_tensors="pt").to(model.device)

# conduct text completion
generated_ids = model.generate(
    **model_inputs,
    max_new_tokens=32768
)
output_ids = generated_ids[0][len(model_inputs.input_ids[0]):].tolist() 

# parsing thinking content
try:
    # rindex finding 151668 (</think>)
    index = len(output_ids) - output_ids[::-1].index(151668)
except ValueError:
    index = 0

thinking_content = tokenizer.decode(output_ids[:index], skip_special_tokens=True).strip("\n")
content = tokenizer.decode(output_ids[index:], skip_special_tokens=True).strip("\n")

# print("thinking content:", thinking_content)
print("content:", content)
texttospeech.speak(content)



