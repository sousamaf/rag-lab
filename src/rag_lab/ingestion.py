"""Ingestão UTF-8 de .txt e .md; uma sentença por unidade, com divisão das muito longas."""

from __future__ import annotations

import hashlib
import re
from collections.abc import Iterator
from pathlib import Path

from langchain_text_splitters import RecursiveCharacterTextSplitter

from rag_lab.config import Settings
from rag_lab.contracts import Chunk
from rag_lab.tagging import (
    TagClassificationError,
    TagClassifier,
    TermTagClassifier,
    load_tag_catalog,
)

# --- G9 · sentence-v2 -------------------------------------------------------------
# Abreviações comuns em português: o ponto delas não termina a sentença.
ABBREVIATIONS = frozenset(
    "sr sra srta dr dra prof profa eng arq adv exmo exma av r art arts cap inc "
    "n nº núm pág págs p pp vol ed etc ex obs aprox tel ltda cia min máx "
    "jan fev abr jun jul ago set out nov".split()
)
HEADING = re.compile(r"^\s{0,3}#{1,6}\s+(.*?)\s*#*\s*$")
LIST_ITEM = re.compile(r"^\s*(?:[-*+]|\d{1,3}[.)])\s+")
# Fim de sentença: pontuação final, aspas/parênteses opcionais, espaço e início da próxima.
SENTENCE_END = re.compile(r"[.!?…]+[\"'”’)\]]*\s+(?=[\"'“‘(\[]?[A-ZÀ-Ý0-9])")


def _ends_with_abbreviation(text: str) -> bool:
    """O ponto final de `text` pertence a uma abreviação ou a uma inicial (J. Silva)?"""
    words = text.rstrip(".").split()
    if not text.endswith(".") or not words:
        return False
    if re.fullmatch(r"\d{1,3}\.", text):  # marcador de lista numerada: "1. Item"
        return True
    last = words[-1].lower().strip("(\"'“‘")
    return last in ABBREVIATIONS or (len(last) == 1 and last.isalpha())


def _split_sentences(paragraph: str) -> list[str]:
    sentences, start = [], 0
    for match in SENTENCE_END.finditer(paragraph):
        candidate = paragraph[start : match.end()].strip()
        if _ends_with_abbreviation(candidate):
            continue
        sentences.append(candidate)
        start = match.end()
    sentences.append(paragraph[start:].strip())
    return [s for s in sentences if s]


def _paragraphs(text: str) -> Iterator[tuple[str | None, list[str]]]:
    """Gera (título da seção, unidades do parágrafo).

    Linha em branco fecha o parágrafo. Título markdown vira metadado, não sentença.
    Linhas quebradas no meio da frase são unidas; cada item de lista é uma unidade.
    """
    section, units, current = None, [], []

    def close_line():
        if current:
            units.append(" ".join(current))
            current.clear()

    for line in text.splitlines():
        heading = HEADING.match(line)
        if not line.strip() or heading:
            close_line()
            if units:
                yield section, units
                units = []
            if heading:
                section = heading.group(1) or None
            continue
        if LIST_ITEM.match(line):
            close_line()
        current.append(line.strip())
    close_line()
    if units:
        yield section, units


def _sentence_v2_parts(text: str) -> Iterator[tuple[str, dict]]:
    for paragraph, (section, units) in enumerate(_paragraphs(text)):
        for unit in units:
            for sentence in _split_sentences(unit):
                yield sentence, {"paragraph": paragraph, "section": section}


def _sentence_v1_parts(text: str) -> Iterator[tuple[str, dict]]:
    # Heurística simples e visível: abreviações e limites linguísticos são uma missão de melhoria.
    for sentence in re.split(r"(?<=[.!?])\s+|\n+", text):
        yield sentence, {}


def split_document(
    source: str, text: str, max_chars: int, splitter: str = "sentence-v1"
) -> list[Chunk]:
    if splitter not in ("sentence-v1", "sentence-v2"):
        raise ValueError(f"Segmentador desconhecido: {splitter}")
    raw = _sentence_v2_parts(text) if splitter == "sentence-v2" else _sentence_v1_parts(text)
    cutter = RecursiveCharacterTextSplitter(chunk_size=max_chars, chunk_overlap=0)
    parts = [
        (part, extra)
        for sentence, extra in raw
        for part in cutter.split_text(sentence)
        if part.strip()
    ]
    document_id = hashlib.sha256(source.encode()).hexdigest()
    return [
        Chunk(
            id=hashlib.sha256(f"{document_id}:{i}:{part}".encode()).hexdigest(),
            document_id=document_id,
            source=source,
            position=i,
            text=part,
            metadata={"unit": "sentence", "splitter": splitter, **extra},
        )
        for i, (part, extra) in enumerate(parts)
    ]


def iter_document_chunks(
    directory: Path, max_chars: int, splitter: str = "sentence-v1"
) -> Iterator[list[Chunk]]:
    directory = directory.resolve()
    if not directory.is_dir():
        raise ValueError("Informe um diretório de documentos existente.")
    paths = sorted(
        p for p in directory.rglob("*") if p.suffix.lower() in {".txt", ".md"} and p.is_file()
    )
    if not paths:
        raise ValueError("Nenhum documento .txt ou .md encontrado.")

    def read_chunks(path: Path) -> list[Chunk]:
        source = path.relative_to(directory).as_posix()
        chunks = split_document(source, path.read_text(encoding="utf-8"), max_chars, splitter)
        if not chunks:
            raise ValueError(f"Documento vazio: {source}")
        return chunks

    return (read_chunks(path) for path in paths)


def ingest_directory(
    directory: Path, settings: Settings, store, providers, *, config_path: Path | None = None
) -> dict:
    documents_to_ingest = iter_document_chunks(
        directory, settings.pipeline.max_sentence_chars, settings.sentence.splitter
    )
    catalog = load_tag_catalog(config_path)
    classifier = (
        TermTagClassifier(catalog)
        if settings.tagging_method == "terms"
        else TagClassifier(catalog, providers)
    )
    store.initialize()
    documents = []
    for chunks in documents_to_ingest:
        source = chunks[0].source
        for chunk in chunks:
            try:
                chunk.metadata["tags"] = classifier.classify(chunk.text)
            except TagClassificationError as error:
                message = f"{source} (trecho {chunk.position}) — {error}"
                raise TagClassificationError(message) from error
        vectors = None
        if settings.modules["embedding"].enabled:
            # Lotes pequenos reduzem uso de memória e tamanho dos requests de modelos locais.
            vectors = []
            for start in range(0, len(chunks), 32):
                vectors.extend(providers.embed([c.text for c in chunks[start : start + 32]]))
        store.replace_document(chunks, vectors, providers.embedding_key if vectors else None)
        documents.append({"source": source, "chunks": len(chunks)})
    return {"documents": documents, "total_chunks": sum(d["chunks"] for d in documents)}
