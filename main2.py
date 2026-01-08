from transformers import pipeline, AutoTokenizer

model_id = "google/functiongemma-270m-it"

tokenizer = AutoTokenizer.from_pretrained(model_id)

pipe = pipeline(
    "text-generation",
    model=model_id,
    tokenizer=tokenizer,
    framework="pt"
)

messages = [
    {"role": "user", "content": "What is a tsunami?"}
]

# Apply the chat template properly
prompt = tokenizer.apply_chat_template(
    messages,
    tokenize=False,
    add_generation_prompt=True
)

output = pipe(
    prompt,
    max_new_tokens=150,
    temperature=0.7,
    do_sample=True
)

print(output[0]["generated_text"])
