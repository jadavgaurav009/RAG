# pip install llama-cpp-python
# pip install "llama-cpp-python==0.3.2" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu

from llama_cpp import Llama

# demo
# Load the model
# llm = Llama(
#     model_path="D:/models/llama-2/llama-2-7b-chat.Q4_K_M.gguf",
#     n_ctx=2048
# )

# # Ask a question
# output = llm(
#     "What is AI? Explain in simple words.",
#     max_tokens=200
# )

# print(output["choices"][0]["text"])

# interactive
llm = Llama(
    model_path="D:/models/llama-2/llama-2-7b-chat.Q4_K_M.gguf",
    n_ctx=2048
)

while True:
    user = input("You: ")
    if user.lower() in ["exit", "quit"]:
        break

    answer = llm(user, max_tokens=200)
    print("AI:", answer["choices"][0]["text"])
