from pydantic_settings import BaseSettings


class Settings(BaseSettings):
    ollama_url: str = "http://localhost:11434"
    qdrant_url: str = "http://localhost:6333"
    llm_model: str = "llama3.2:3b"
    embed_model: str = "nomic-embed-text"


settings = Settings()