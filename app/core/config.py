"""Service configuration (specs/LAB-38, data-model.md)."""

from functools import lru_cache

from pydantic import Field
from pydantic_settings import BaseSettings, SettingsConfigDict

# Apache-2.0, trained on mMARCO (it includes Spanish). The revision is a commit, never a moving branch (research R2).
DEFAULT_MODEL_NAME = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
DEFAULT_MODEL_REVISION = "1427fd652930e4ba29e8149678df786c240d8825"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(env_prefix="RERANK_", env_ignore_empty=True, populate_by_name=True)

    model_name: str = DEFAULT_MODEL_NAME
    model_revision: str | None = DEFAULT_MODEL_REVISION
    max_candidates: int = Field(50, ge=1)
    max_text_length: int = Field(8000, ge=1)
    max_query_length: int = Field(2000, ge=1)
    max_body_bytes: int = Field(1024 * 1024, ge=1)
    batch_size: int = Field(16, ge=1)
    # 512 is the longest input of the model (its position embeddings).
    max_tokens: int = Field(512, ge=8, le=512)
    # 0 keeps the default of torch (one thread per core).
    torch_threads: int = Field(0, ge=0)


@lru_cache
def get_settings() -> Settings:
    return Settings()
