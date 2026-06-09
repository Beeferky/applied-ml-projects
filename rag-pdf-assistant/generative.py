from abc import abstractmethod
from typing import Generator, List, Dict

import ollama
from pydantic import BaseModel


class BaseLLM(BaseModel):
    """A generative model that takes in chat messages."""

    @abstractmethod
    def generate(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        """Generate a text response from past messages"""


class SillyLLM(BaseLLM):
    """A toy LLM that simply counts the number of past messages and echoes them back."""

    def generate(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        list_of_past = [f'''{m['role']}: "{m['content'][0:40]}..."''' for m in messages]
        yield "DEBUG LLM RESPONSE \n\n I see {} past messages starting with: \n\n  {}".format(
            len(messages), ',\n\n'.join(list_of_past)
        )


class LocalLLM(BaseLLM):
    """
    Requires Ollama installed and `ollama serve` running locally.

    CPU works but is slow; Ollama uses the GPU automatically when available.
    """
    model_name: str = 'mistral'

    def set_model(self, model_name: str):
        """Dynamically update the model used by the LocalLLM."""
        self.model_name = model_name

    def check_server_status(self) -> bool:
        """Check if the Ollama server is running and reachable."""
        try:
            ollama.list()
            return True
        except Exception:
            return False

    def generate(self, messages: List[Dict[str, str]]) -> Generator[str, None, None]:
        return self.generate_ollama_directly(messages)

    def generate_ollama_directly(
        self, messages: List[Dict[str, str]]
    ) -> Generator[str, None, None]:
        """Use Ollama to generate responses with streaming enabled."""
        try:
            response = ollama.chat(
                model=self.model_name,
                messages=messages,
                stream=True,
            )
            for chunk in response:
                yield chunk['message']['content']
        except Exception as e:
            yield f"Error from Ollama: {e}"
