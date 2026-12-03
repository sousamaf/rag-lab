"""Contrato do YAML. Opções desconhecidas são erros, evitando experimentos silenciosos."""

from __future__ import annotations

import os
import re
from pathlib import Path
from typing import Annotated, Literal

import yaml
from dotenv import load_dotenv
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SerializeAsAny,
    StrictBool,
    StrictFloat,
    StrictInt,
    StrictStr,
    field_validator,
    model_validator,
)

MODULE_ORDER = (
    "multi_query",
    "hyde",
    "decomposicao",
    "tfidf",
    "bm25",
    "embedding",
    "hybrid",
    "reranking",
    "sentence",
    "compressao",
)
TaggingMethod = Literal["llm", "terms"]
TAGGING_METHOD_ENV = "${RAG_TAG_CLASSIFIER:-llm}"
RETRIEVER_NAMES = ("tfidf", "bm25", "embedding")
RetrieverName = Literal["tfidf", "bm25", "embedding"]
FusionStrategy = Literal["rrf", "weighted_rrf", "convex", "dbsf"]
RerankingStrategy = Literal["lexical", "cross_encoder"]
SentenceSplitter = Literal["sentence-v1", "sentence-v2"]
Weight = Annotated[
    StrictFloat | StrictInt,
    Field(ge=0, le=100, allow_inf_nan=False),
    AfterValidator(float),
]


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Endpoint(StrictModel):
    provider: Literal["ollama", "openai"]
    base_url: str = Field(min_length=1)
    model: str = Field(min_length=1)
    api_key_env: str = Field(min_length=1)
    timeout: float = Field(default=120, gt=0, le=600)


class LLMConfig(Endpoint):
    temperature: float = Field(default=0, ge=0, le=2)


class EmbeddingConfig(Endpoint):
    dimensions: int = Field(gt=0, le=16000)


class Switch(StrictModel):
    enabled: StrictBool


class DecomposicaoSwitch(Switch):
    """Os padrões reproduzem a referência: uma subpergunta por linha, sempre decompõe."""

    strategy: Literal["reference", "structured"] = "reference"
    skip_simple: StrictBool = False  # só com `structured`: pergunta simples não é decomposta


class BM25Switch(Switch):
    """BM25 aceita parâmetros opcionais; os padrões reproduzem a referência (Lucene)."""

    k1: float = Field(default=1.5, ge=0, le=10)
    b: float = Field(default=0.75, ge=0, le=1)
    idf: Literal["lucene", "okapi", "classic"] = "lucene"
    min_idf: float = Field(default=0, ge=0, le=20)  # 0 = não ignora nenhum termo da consulta


class PipelineConfig(StrictModel):
    top_k: int = Field(default=5, ge=1, le=100)
    candidate_k: int = Field(default=12, ge=1, le=100)
    rrf_k: int = Field(default=60, ge=1)
    expanded_queries: int = Field(default=3, ge=1, le=10)
    sentence_radius: int = Field(default=1, ge=0, le=10)
    max_context_chars: int = Field(default=12000, ge=100, le=100000)
    max_sentence_chars: int = Field(default=1000, ge=100, le=10000)


class HybridConfig(StrictModel):
    strategy: FusionStrategy = "rrf"
    weights: dict[RetrieverName, Weight] = Field(default_factory=dict)


class EmbeddingModuleConfig(StrictModel):
    """Opções do módulo Embedding (G6). Prefixo vazio reproduz a busca original."""

    # Instrução aplicada só às perguntas (busca assimétrica). Ex. para o EmbeddingGemma:
    # "task: search result | query: ". Não altera os vetores dos trechos já indexados.
    query_prefix: StrictStr = Field(default="", max_length=200)
    # Consulta dupla: vetoriza a pergunta com e sem prefixo e busca com a média normalizada
    # dos dois vetores (equivale a ordenar pela média dos dois cossenos). Exige query_prefix.
    dual_query: StrictBool = False

    @model_validator(mode="after")
    def validate_dual_query(self) -> EmbeddingModuleConfig:
        if self.dual_query and not self.query_prefix:
            raise ValueError("embedding.dual_query exige embedding.query_prefix.")
        return self


class RerankingConfig(StrictModel):
    """G8: 'lexical' é a referência do professor; 'cross_encoder' lê pergunta e trecho juntos."""

    strategy: RerankingStrategy = "lexical"
    model: str = Field(default="cross-encoder/mmarco-mMiniLMv2-L12-H384-v1", min_length=1)
    device: str | None = None  # None: o sentence-transformers escolhe (cuda, mps ou cpu)
    max_length: int = Field(default=512, ge=32, le=8192)  # tokens do par pergunta + trecho
    batch_size: int = Field(default=16, ge=1, le=512)


class SentenceConfig(StrictModel):
    merge_overlaps: StrictBool = False
    # G9: o segmentador vale na INGESTÃO; ao trocá-lo, reingira os documentos.
    splitter: SentenceSplitter = "sentence-v1"
    # G9: a janela não atravessa parágrafos; exige o metadado gravado pelo sentence-v2.
    respect_paragraphs: StrictBool = False
    # G9: com a mescla, preenche as vagas liberadas com os próximos candidatos do ranking.
    refill: StrictBool = False

    @model_validator(mode="after")
    def refill_requires_merge(self) -> SentenceConfig:
        if self.refill and not self.merge_overlaps:
            raise ValueError("sentence.refill: true exige sentence.merge_overlaps: true.")
        return self


class Settings(StrictModel):
    database_url: str = Field(min_length=1, repr=False)
    llm: LLMConfig
    embeddings: EmbeddingConfig
    pipeline: PipelineConfig
    modules: dict[str, SerializeAsAny[Switch]]
    tagging_method: TaggingMethod = "llm"
    hybrid: HybridConfig = Field(default_factory=HybridConfig)
    # Seção do módulo G6; não confundir com `embeddings`, que configura o endpoint do modelo.
    embedding: EmbeddingModuleConfig = Field(default_factory=EmbeddingModuleConfig)
    reranking: RerankingConfig = Field(default_factory=RerankingConfig)
    sentence: SentenceConfig = Field(default_factory=SentenceConfig)

    @field_validator("modules", mode="before")
    @classmethod
    def parse_decomposicao_options(cls, modules):
        if isinstance(modules, dict) and isinstance(modules.get("decomposicao"), dict):
            options = DecomposicaoSwitch.model_validate(modules["decomposicao"])
            modules = {**modules, "decomposicao": options}
        return modules

    @field_validator("modules", mode="before")
    @classmethod
    def parse_bm25_options(cls, modules):
        if isinstance(modules, dict) and isinstance(modules.get("bm25"), dict):
            modules = {**modules, "bm25": BM25Switch.model_validate(modules["bm25"])}
        return modules

    @model_validator(mode="after")
    def validate_pipeline(self) -> Settings:
        if set(self.modules) != set(MODULE_ORDER):
            raise ValueError(f"modules deve declarar exatamente: {', '.join(MODULE_ORDER)}")
        active_retrievers = {name for name in RETRIEVER_NAMES if self.modules[name].enabled}
        if self.modules["hybrid"].enabled:
            if len(active_retrievers) < 2:
                raise ValueError("Hybrid exige ao menos dois recuperadores ativos.")
            if self.hybrid.strategy == "rrf" and self.hybrid.weights:
                raise ValueError("A estratégia 'rrf' não aceita weights; use 'weighted_rrf'.")
            if self.hybrid.strategy == "weighted_rrf" and not self.hybrid.weights:
                raise ValueError("A estratégia 'weighted_rrf' exige weights explícitos.")
            if self.hybrid.weights:
                if set(self.hybrid.weights) != active_retrievers:
                    raise ValueError(
                        "hybrid.weights deve declarar exatamente os recuperadores ativos."
                    )
                if sum(self.hybrid.weights.values()) <= 0:
                    raise ValueError("hybrid.weights exige ao menos um peso maior que zero.")
        decomposicao = self.modules["decomposicao"]
        if (
            isinstance(decomposicao, DecomposicaoSwitch)
            and decomposicao.skip_simple
            and decomposicao.strategy != "structured"
        ):
            raise ValueError("skip_simple exige strategy 'structured'.")
        if self.modules["hyde"].enabled and not self.modules["embedding"].enabled:
            raise ValueError("HyDE exige Embedding ativo.")
        if self.sentence.respect_paragraphs and self.sentence.splitter != "sentence-v2":
            raise ValueError("sentence.respect_paragraphs exige sentence.splitter: sentence-v2.")
        if self.pipeline.candidate_k < self.pipeline.top_k:
            raise ValueError("candidate_k deve ser maior ou igual a top_k.")
        return self


def _expand(value):
    """Expande variáveis nos valores após ler YAML, sem reinterpretar senhas como YAML."""
    if isinstance(value, dict):
        return {key: _expand(item) for key, item in value.items()}
    if isinstance(value, list):
        return [_expand(item) for item in value]
    if not isinstance(value, str):
        return value

    def replace(match):
        name, default = match.group(1), match.group(2)
        result = os.getenv(name, default)
        if result is None:
            raise ValueError(f"Variável de ambiente ausente: {name}")
        return result

    return re.sub(r"\$\{([A-Za-z_][A-Za-z0-9_]*)(?::-([^}]*))?\}", replace, value)


def configuration_path(path: str | Path | None = None) -> Path:
    return Path(path or os.getenv("RAG_CONFIG", "config/lab.yaml"))


def load_settings(path: str | Path | None = None) -> Settings:
    load_dotenv(Path.cwd() / ".env", override=False)
    with configuration_path(path).open(encoding="utf-8") as file:
        data = yaml.safe_load(file)
    if isinstance(data, dict):
        data.setdefault("tagging_method", TAGGING_METHOD_ENV)
    return Settings.model_validate(_expand(data))
