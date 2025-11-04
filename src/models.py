import os
from utils import get_response_text
import time
import requests

class BaseModel:
    def __init__(self):
        self.model = None

    def prepare_input(self, sys_prompt,  user_prompt_filled):
        raise NotImplementedError("This method should be overridden by subclasses.")

    def call_model(self, model_input):
        raise NotImplementedError("This method should be overridden by subclasses.")
    
class ClaudeModel(BaseModel):     
    def __init__(self, params):
        super().__init__()  
        from anthropic import Anthropic, HUMAN_PROMPT, AI_PROMPT
        self.anthropic = Anthropic(
            api_key= os.environ.get("ANTHROPIC_API_KEY"),
        )
        self.params = params
        self.human_prompt = HUMAN_PROMPT
        self.ai_prompt = AI_PROMPT

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = f"{self.human_prompt} {sys_prompt} {user_prompt_filled}{self.ai_prompt}"
        return model_input

    def call_model(self, model_input):
        completion = self.anthropic.completions.create(
            model=self.params['model_name'],
            max_tokens_to_sample=4096,
            prompt=model_input,
            temperature=0
        )
        return completion.completion
    
class GPTModel(BaseModel):
    def __init__(self, params):
        super().__init__()  
        from openai import OpenAI
        self.client = OpenAI(
            api_key = os.environ.get("OPENAI_API_KEY"),
            organization = os.environ.get("OPENAI_ORGANIZATION")
        )
        self.params = params

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = [
            {"role": "system", "content":sys_prompt},
            {"role": "user", "content": user_prompt_filled}
        ]
        return model_input

    def call_model(self, model_input):
        completion = self.client.chat.completions.create(
            model=self.params['model_name'],
            messages=model_input,
            temperature=0
        )
        return completion.choices[0].message.content
    
import together   
class TogetherAIModel(BaseModel): 
    def __init__(self, params):
        super().__init__()  
        
        from src.prompts.prompt_template import PROMPT_TEMPLATE
        
        self.params = params
        self.model = self.params['model_name']
        self.prompt = PROMPT_TEMPLATE[self.model]

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = self.prompt.format(sys_prompt = sys_prompt, user_prompt = user_prompt_filled)
        return model_input
    
    def call_model(self, model_input, retries=3, delay=2, max_tokens =512):
        attempt = 0
        while attempt < retries:
            try:
                completion = together.Complete.create(
                    model=self.model,
                    prompt=model_input,
                    max_tokens=max_tokens,
                    temperature=0
                )
                return completion['choices'][0]['text']
            except Exception as e:
                attempt += 1
                max_tokens = max_tokens // 2
                print(f"Attempt {attempt}: An error occurred - {e}")
                if attempt < retries:
                    time.sleep(delay)  # Wait for a few seconds before retrying
                else:
                    return ""
    
# class LlamaModel(BaseModel):     
#     def __init__(self, params):
#         super().__init__()  
#         import transformers
#         import torch
#         tokenizer = transformers.AutoTokenizer.from_pretrained(params['model_name'])
#         self.pipeline = transformers.pipeline(
#             "text-generation",
#             model=params['model_name'],
#             tokenizer=tokenizer,
#             torch_dtype=torch.bfloat16,
#             device_map="auto",
#             max_length=4096,
#             do_sample=False, # temperature=0
#             eos_token_id=tokenizer.eos_token_id,
#         )

#     def prepare_input(self, sys_prompt, user_prompt_filled):
#         model_input = f"[INST] <<SYS>>\n{sys_prompt}\n<</SYS>>\n\n{user_prompt_filled} [/INST]"
#         return model_input

#     def call_model(self, model_input):
#         output = self.pipeline(model_input)
#         return get_response_text(output, "[/INST]")
    
def _p(p, key, default=None):
    return p.get(key, default) if isinstance(p, dict) else getattr(p, key, default)

class LlamaModel(BaseModel):
    def __init__(self, params):
        super().__init__()
        raw_name = str(_p(params, "model_name"))
        # only replace once if no colon present
        self.model = raw_name if ":" in raw_name else raw_name.replace("-", ":", 1)
        self.output_safe_name = self.model.replace(":", "-")
        self.host = _p(params, "ollama_host", "http://127.0.0.1:11434")
        # generation options
        self.options = {
            "temperature": float(_p(params, "temperature", 0)),
            "top_p": float(_p(params, "top_p", 0.1)),
            "num_predict": int(_p(params, "max_tokens", 512)),
            "num_ctx": int(_p(params, "num_ctx", 2048)),
            "stop": [
                "\nObservation(JSON):",     # don’t drift back into the next section
                "\nTool Response:",
                "\nFinal Answer:"           # stop once it prints the header; you then drive a 2nd short decode for the answer
            ],
        }

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = f'[INST] {sys_prompt}{user_prompt_filled} [/INST]'
        return model_input

    def call_model(self, model_input: str) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": model_input,
                "stream": False,
                "options": self.options,   # <— options go here
            },
            timeout=600,
        )
        r.raise_for_status()
        data = r.json()
        text = data.get("response")
        if not isinstance(text, str) or text == "":
            # Fail fast so the runner doesn’t cache a bad/None value
            raise RuntimeError(f"Ollama returned no text: {data}")
        return text
    
class QwenModel(BaseModel):
    def __init__(self, params):
        super().__init__()
        raw_name = str(_p(params, "model_name"))
        # only replace once if no colon present
        self.model = raw_name if ":" in raw_name else raw_name.replace("-", ":", 1)
        self.output_safe_name = self.model.replace(":", "-")
        self.host = _p(params, "ollama_host", "http://127.0.0.1:11434")
        # generation options
        self.options = {
            "temperature": float(_p(params, "temperature", 0)),
            "top_p": float(_p(params, "top_p", 0.1)),
            "num_predict": int(_p(params, "max_tokens", 2048)),
            "num_ctx": int(_p(params, "num_ctx", 2048)),
        }

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = f"<|im_start|>system{sys_prompt}<|im_end|><|im_start|>user{user_prompt_filled}<|im_end|><|im_start|>assistant"
        return model_input
    
    def call_model(self, model_input: str) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": model_input,
                "stream": False,
                "options": self.options, 
            },
            timeout=600,
        )
        r.raise_for_status()
        data = r.json()
        text = data.get("response")
        if not isinstance(text, str) or text == "":
            # Fail fast so the runner doesn’t cache a bad/None value
            raise RuntimeError(f"Ollama returned no text: {data}")
        return text
    
class GemmaModel(BaseModel):
    def __init__(self, params):
        super().__init__()
        raw_name = str(_p(params, "model_name"))
        # only replace once if no colon present
        self.model = raw_name if ":" in raw_name else raw_name.replace("-", ":", 1)
        self.output_safe_name = self.model.replace(":", "-")
        self.host = _p(params, "ollama_host", "http://127.0.0.1:11434")
        # generation options
        self.options = {
            "temperature": float(_p(params, "temperature", 0)),
            "top_p": float(_p(params, "top_p", 0.1)),
            "num_predict": int(_p(params, "max_tokens", 512)),
            "num_ctx": int(_p(params, "num_ctx", 2048)),
        }

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = f"{sys_prompt}{user_prompt_filled}"
        return model_input

    def call_model(self, model_input: str) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": model_input,
                "stream": False,
                "options": self.options, 
            },
            timeout=600,
        )
        r.raise_for_status()
        data = r.json()
        text = data.get("response")
        if not isinstance(text, str) or text == "":
            # Fail fast so the runner doesn’t cache a bad/None value
            raise RuntimeError(f"Ollama returned no text: {data}")
        return text
    

class MistralModel(BaseModel):
    def __init__(self, params):
        super().__init__()
        raw_name = str(_p(params, "model_name"))
        # only replace once if no colon present
        self.model = raw_name if ":" in raw_name else raw_name.replace("-", ":", 1)
        self.output_safe_name = self.model.replace(":", "-")
        self.host = _p(params, "ollama_host", "http://127.0.0.1:11434")
        # generation options
        self.options = {
            "temperature": float(_p(params, "temperature", 0)),
            "top_p": float(_p(params, "top_p", 0.1)),
            "num_predict": int(_p(params, "max_tokens", 512)),
            "num_ctx": int(_p(params, "num_ctx", 2048)),
        }

    def prepare_input(self, sys_prompt, user_prompt_filled):
        model_input = f"{sys_prompt}{user_prompt_filled}"
        return model_input

    def call_model(self, model_input: str) -> str:
        r = requests.post(
            f"{self.host}/api/generate",
            json={
                "model": self.model,
                "prompt": model_input,
                "stream": False,
                "options": self.options, 
            },
            timeout=600,
        )
        r.raise_for_status()
        data = r.json()
        text = data.get("response")
        if not isinstance(text, str) or text == "":
            # Fail fast so the runner doesn’t cache a bad/None value
            raise RuntimeError(f"Ollama returned no text: {data}")
        return text
    
MODELS = {
    "Claude": ClaudeModel,
    "GPT": GPTModel,
    # "Llama": LlamaModel,
    "TogetherAI": TogetherAIModel,
    "Llama": LlamaModel, 
    "Qwen": QwenModel,
    "Gemma": GemmaModel,
    "Mistral": MistralModel,
    "GemmaTest": GemmaModel
}   