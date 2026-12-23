import os

import requests

from memsearcher.memcredit.parser import extract_memory, extract_tool_calls
from memsearcher.retrieval import batch_search


class MemSearcher:
    system_prompt = """In this environment you have access to a set of tools you can use to assist with the user query. \
You will answer a complex question through iterative reasoning, tool call, and memory update. 

Here are available functions in JSONSchema format: 
```json
[
    {
        "type": "function",
        "function": {
            "name": "wikipedia_search",
            "description": "Search Wikipedia for a given query.",
            "parameters": {
                "type": "object",
                "properties": {
                    "query": {
                        "type": "string",
                        "description": "Query to search for."
                    },
                    "top_n": {
                        "type": "integer",
                        "description": "Number of results to return. The default value is 5.",
                        "default": 5
                    }
                },
                "required": [
                    "query"
                ]
            }
        }
    }
]
```

You will be presented with the question and a previous memory. \
You need to first think about the reasoning process within <think> </think> tags and then choose one:
1. If you have got the answer from the previous memory, enclose it within \\boxed{} with latex format and do not call functions, \
i.e., <think> Based on the previous memory, I get the weather information. </think> The weather in Beijing on \
2025-04-01 is \\[ \\boxed{20C} \\].
2. If you find you lack some knowledge to solve the question, conduct function calling to get the information. \
The function calling is enclosed within <tool_call> </tool_call> tags. The results of the function calls will be given back to you after execution. \
Please read the results carefully and update the memory with new information that helps to answer the question, while retaining all \
relevant details from the previous memory.

For function call, return a json object with function name and arguments within <tool_call></tool_call> XML tags:
<tool_call>
{"name": <function-name>, "arguments": <args-json-object>}
</tool_call>"""

    user_prompt = """<question> {question} </question>

<memory> {memory} </memory>"""

    def __init__(self, model_url, executor_url, max_turns):
        self.model_url = model_url
        self.executor_url = executor_url
        self.max_turns = max_turns

    def init_prompt(self, func_schemas, question, memory=""):
        system_prompt = f"<|im_start|>system\n{self.system_prompt}<|im_end|>"
        user_prompt = "<|im_start|>user\n{}<|im_end|>".format(self.user_prompt.format(question=question, memory=memory))
        assistant_prefix = "<|im_start|>assistant\n<think>"
        return system_prompt + "\n" + user_prompt + "\n" + assistant_prefix

    def cat_assistant_response(self, curr_prompt, assistant_response):
        return curr_prompt + assistant_response + "<|im_end|>"

    def cat_tool_results(self, curr_prompt, tool_calls, results):
        tool_response_str = ""
        for tool_call, result in zip(tool_calls, results):
            tool_response_str += f"<tool_response>{tool_call}\n{result}\n</tool_response>\nPlease read the tool response carefully and update the memory with new information that helps to answer the question, while retaining all relevant details from the previous memory. Return the updated memory within <memory> </memory> tags."
        tool_response_str = f"<|im_start|>user\n{tool_response_str}<|im_end|>"
        assistant_prefix = "<|im_start|>assistant\n"
        return curr_prompt + "\n" + tool_response_str + "\n" + assistant_prefix

    def execute_tool_calls(self, env, tool_calls):
        return batch_search(tool_calls)

    def _generate(self, prompt, temperature):
        params = {"temperature": temperature, "max_new_tokens": 512}
        response = requests.post(f"{self.model_url}/generate", json={"text": prompt, "sampling_params": params})
        return response.json()["text"]

    def run(self, env, func_schemas, question, tokenizer=None):
        temperature = float(os.environ.get("MEMSEARCHER_TEMPERATURE", "0.0"))
        lengths = []
        prompt = self.init_prompt(func_schemas, question)
        for turn in range(self.max_turns):
            response = self._generate(prompt, temperature)
            prompt = self.cat_assistant_response(prompt, response)
            calls = extract_tool_calls(response)
            if calls:
                results = self.execute_tool_calls(env, calls)
                prompt = self.cat_tool_results(prompt, calls, results)
                response = self._generate(prompt, temperature)
                prompt = self.cat_assistant_response(prompt, response)

            lengths.append(len(tokenizer(prompt)["input_ids"]) if tokenizer is not None else 0)
            if not calls or turn == self.max_turns - 1:
                break
            memory = extract_memory(response)
            if not memory:
                break
            prompt = self.init_prompt(func_schemas, question, memory)
        return prompt, lengths
