# pip install huggingface-hub
# pip install llama-cpp-python
# pip install "llama-cpp-python==0.3.2" --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu
from llama_cpp import Llama
llm = Llama(model_path="D:\models\llama-2\llama-2-7b-chat.Q4_K_M.gguf", chat_format="chatml")
result = llm.create_chat_completion(
    messages=[
        {
            "role": "system",
            "content": "You are a helpful assistant that outputs in JSON.",
        },
        {"role": "user", "content": "Who won the world series in 2020"},
    ],
    response_format={
        "type": "json_object",
        "schema": {
            "type": "object",
            "properties": {"team_name": {"type": "string"}},
            "required": ["team_name"],
        },
    },
    temperature=0.7,
)
print("result: ",result)
print("output: ",result["choices"][0]["message"]["content"])
