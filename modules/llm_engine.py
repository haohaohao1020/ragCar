import os
from typing import Optional, Generator
from langchain_core.language_models import BaseLLM
from langchain_core.callbacks import CallbackManagerForLLMRun
from langchain_core.outputs import LLMResult, Generation
from pydantic import Field
import torch
from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    pipeline,
)
from config.config import (
    LLM_MODEL_PATH,
    LLM_MODEL_NAME,
    LLM_TEMPERATURE,
    LLM_MAX_TOKENS,
    LLM_TOP_P,
)


class LocalLLM(BaseLLM):
    model_name: str = Field(default=LLM_MODEL_NAME)
    model_path: str = Field(default=LLM_MODEL_PATH)
    temperature: float = Field(default=LLM_TEMPERATURE)
    max_tokens: int = Field(default=LLM_MAX_TOKENS)
    top_p: float = Field(default=LLM_TOP_P)
    model: Optional[AutoModelForCausalLM] = None
    tokenizer: Optional[AutoTokenizer] = None
    pipe: Optional[pipeline] = None

    class Config:
        arbitrary_types_allowed = True

    @property
    def _llm_type(self) -> str:
        return "local_llm"

    def load_model(self):
        print(f"正在加载大模型: {self.model_name}")
        try:
            if os.path.exists(self.model_path):
                print(f"从本地加载模型: {self.model_path}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_path,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )
            else:
                print(f"从HuggingFace加载模型: {self.model_name}")
                self.tokenizer = AutoTokenizer.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                )
                self.model = AutoModelForCausalLM.from_pretrained(
                    self.model_name,
                    trust_remote_code=True,
                    torch_dtype=torch.float16,
                    device_map="auto",
                    low_cpu_mem_usage=True,
                )

            self.pipe = pipeline(
                "text-generation",
                model=self.model,
                tokenizer=self.tokenizer,
                torch_dtype=torch.float16,
                device_map="auto",
            )
            print("大模型加载成功")
            return True
        except Exception as e:
            print(f"大模型加载失败: {str(e)}")
            return False

    def _generate(
        self,
        prompts: list[str],
        stop: Optional[list[str]] = None,
        run_manager: Optional[CallbackManagerForLLMRun] = None,
        **kwargs,
    ) -> LLMResult:
        if self.pipe is None:
            if not self.load_model():
                return LLMResult(generations=[[Generation(text="模型加载失败，请检查配置")]])

        generations = []
        for prompt in prompts:
            try:
                response = self._call_llm(prompt)
                generations.append([Generation(text=response)])
            except Exception as e:
                print(f"生成回答失败: {str(e)}")
                generations.append([Generation(text=f"生成回答时发生错误: {str(e)}")])

        return LLMResult(generations=generations)

    def _call_llm(self, prompt: str) -> str:
        messages = [
            {"role": "system", "content": "你是一个专业的汽车知识问答助手，回答要准确、专业。"},
            {"role": "user", "content": prompt},
        ]

        try:
            with torch.no_grad():
                outputs = self.pipe(
                    messages,
                    max_new_tokens=self.max_tokens,
                    temperature=self.temperature,
                    top_p=self.top_p,
                    do_sample=True,
                    pad_token_id=self.tokenizer.eos_token_id,
                )

            generated_text = outputs[0]["generated_text"]
            if isinstance(generated_text, list):
                for msg in generated_text:
                    if msg.get("role") == "assistant":
                        return msg.get("content", "")
            elif isinstance(generated_text, str):
                return generated_text
            return str(generated_text)

        except Exception as e:
            print(f"LLM推理失败: {str(e)}")
            return f"推理过程中发生错误: {str(e)}"

    def update_params(self, temperature: Optional[float] = None, max_tokens: Optional[int] = None, top_p: Optional[float] = None):
        if temperature is not None:
            self.temperature = temperature
        if max_tokens is not None:
            self.max_tokens = max_tokens
        if top_p is not None:
            self.top_p = top_p
        print(f"LLM参数已更新: temperature={self.temperature}, max_tokens={self.max_tokens}, top_p={self.top_p}")

    def get_model_stats(self) -> dict:
        return {
            "model_name": self.model_name,
            "model_loaded": self.model is not None,
            "temperature": self.temperature,
            "max_tokens": self.max_tokens,
            "top_p": self.top_p,
        }


class LLMEngine:
    def __init__(self):
        self.llm = LocalLLM()
        self.is_loaded = False

    def initialize(self) -> bool:
        self.is_loaded = self.llm.load_model()
        return self.is_loaded

    def generate(self, prompt: str, context: str = "", chat_history: str = "") -> str:
        if not self.is_loaded:
            return "模型未初始化，请先加载模型"

        try:
            full_prompt = self._build_prompt(prompt, context, chat_history)
            response = self.llm._call_llm(full_prompt)
            return response.strip()
        except Exception as e:
            print(f"生成回答失败: {str(e)}")
            return f"生成回答失败: {str(e)}"

    def generate_stream(self, prompt: str, context: str = "", chat_history: str = "") -> Generator[str, None, None]:
        if not self.is_loaded:
            yield "模型未初始化，请先加载模型"
            return

        try:
            full_prompt = self._build_prompt(prompt, context, chat_history)
            messages = [
                {"role": "system", "content": "你是一个专业的汽车知识问答助手，回答要准确、专业。"},
                {"role": "user", "content": full_prompt},
            ]

            if self.llm.pipe is None:
                yield "模型未加载"
                return

            with torch.no_grad():
                streamer = self.llm.tokenizer.apply_chat_template(
                    messages,
                    tokenize=False,
                    add_generation_prompt=True,
                )
                yield self.llm._call_llm(full_prompt)

        except Exception as e:
            yield f"生成回答失败: {str(e)}"

    def _build_prompt(self, question: str, context: str = "", chat_history: str = "") -> str:
        prompt_parts = []

        if context:
            prompt_parts.append(f"【参考资料】\n{context}")

        if chat_history:
            prompt_parts.append(f"【历史对话】\n{chat_history}")

        prompt_parts.append(f"【问题】\n{question}")

        if context:
            prompt_parts.append("""
【回答要求】
1. 请严格基于上面的参考资料回答问题
2. 如果参考资料中没有相关内容，请说"抱歉，知识库中暂未收录相关内容，无法为您解答。"
3. 回答要准确、专业、条理清晰
4. 不要编造参考资料中没有的信息
""")
        else:
            prompt_parts.append("""
【回答要求】
请根据你的知识回答这个问题，但请注意，如果涉及到具体的汽车参数、维修方法等专业内容，请建议用户查询专业资料。
""")

        return "\n\n".join(prompt_parts)

    def get_stats(self) -> dict:
        return {
            "is_loaded": self.is_loaded,
            **self.llm.get_model_stats(),
        }
