from transformers import pipeline

chatbot = pipeline(
    "text-generation",
    model="mistralai/Mistral-7B-Instruct-v0.2",
    device_map="auto",
    torch_dtype="auto",
    framework="pt"
)

print("Mistral Chatbot (type 'exit' to quit)")

while True:
    user = input("You: ")
    if user.lower() == "exit":
        break

    prompt = f"<s>[INST] {user} [/INST]"

    output = chatbot(
        prompt,
        max_new_tokens=150,
        do_sample=True,
        temperature=0.7
    )

    print("Bot:", output[0]["generated_text"])
