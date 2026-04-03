from .base import BaseModel, ModelResponse
from scheming_eval.utils.config import ModelConfig

def create_model(config: ModelConfig) -> BaseModel:
    if config.provider == "anthropic":
        from .anthropic import AnthropicModel
        return AnthropicModel(model_name=config.model_name,
                              temperature=config.temperature,
                              max_tokens=config.max_tokens,
                              **config.extra)
    elif config.provider == "openai":
        from .openai import OpenAIModel
        return OpenAIModel(model_name=config.model_name,
                           temperature=config.temperature,
                           max_tokens=config.max_tokens,
                           extra=config.extra)
    elif config.provider == "openai_responses":
        from .openai import OpenAIResponsesModel
        return OpenAIResponsesModel(model_name=config.model_name,
                                    max_tokens=config.max_tokens)
    elif config.provider == "openrouter":
        from .openai import OpenRouterModel
        return OpenRouterModel(model_name=config.model_name,
                               temperature=config.temperature,
                               max_tokens=config.max_tokens,
                               extra=config.extra)
    elif config.provider == "together":
        from .together import TogetherModel
        return TogetherModel(model_name=config.model_name,
                             temperature=config.temperature,
                             max_tokens=config.max_tokens,
                             extra=config.extra)
    elif config.provider == "groq":
        from .groq import GroqModel
        return GroqModel(model_name=config.model_name,
                         temperature=config.temperature,
                         max_tokens=config.max_tokens,
                         extra=config.extra)
    elif config.provider == "deepseek":
        from .deepseek import DeepSeekModel
        return DeepSeekModel(model_name=config.model_name,
                             temperature=config.temperature,
                             max_tokens=config.max_tokens,
                             extra=config.extra)
    raise ValueError(f"Unknown provider: {config.provider}")