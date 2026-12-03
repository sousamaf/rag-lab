"""Confere a segmentação e as referências do gabarito G3 sem consultar modelos ou banco."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from rag_lab.ingestion import iter_document_chunks

ROOT = Path(__file__).resolve().parent
CORPUS_DIR = ROOT / "corpus"
GOLD_PATH = ROOT / "perguntas_gabarito.yaml"
EXPECTED_DOCUMENTS = 12
EXPECTED_PROFILES = {"literal": 5, "semantica": 5, "composta": 16, "sem_resposta": 4}


def check_segmentation(paths: list[Path], chunks: dict[str, str]) -> None:
    """O gabarito usa a posição da linha; a segmentação do ingestor precisa coincidir com ela."""
    for path in paths:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        assert lines and all(lines), f"Linha vazia em {path.name}"

        segmented = [chunks[f"{path.name}:{position}"] for position in range(len(lines))]
        assert segmented == lines, f"Segmentação diferente das linhas em {path.name}"


def check_question(question: dict, chunks: dict[str, str]) -> None:
    question_id = question["id"]
    assert question["pergunta"].strip() and question["deve_conter"], question_id

    parts = question["partes"]
    relevant = question["relevantes"]
    references = [reference for part in parts for reference in part]
    assert all(parts), f"Parte vazia em {question_id}"
    assert len(references) == len(set(references)), f"Trecho repetido em {question_id}"
    assert set(references) == set(relevant), f"Partes e relevantes divergem em {question_id}"
    for reference in references:
        assert reference in chunks, f"Trecho inexistente em {question_id}: {reference}"

    if question["perfil"] == "composta":
        assert len(parts) >= 2, f"Pergunta composta sem partes suficientes: {question_id}"
        sources = {reference.rsplit(":", 1)[0] for reference in references}
        assert len(sources) >= 2, f"Pergunta composta em um só documento: {question_id}"
    if question["perfil"] == "sem_resposta":
        assert not parts and not relevant, f"Sem resposta com evidência em {question_id}"


def main() -> None:
    paths = sorted(CORPUS_DIR.glob("*.md"))
    assert len(paths) == EXPECTED_DOCUMENTS, (
        f"Esperados {EXPECTED_DOCUMENTS} documentos; encontrados {len(paths)}"
    )

    chunks = {}
    for document in iter_document_chunks(CORPUS_DIR, max_chars=1000):
        for chunk in document:
            chunks[f"{chunk.source}:{chunk.position}"] = chunk.text
    check_segmentation(paths, chunks)

    questions = yaml.safe_load(GOLD_PATH.read_text(encoding="utf-8"))["perguntas"]
    profile_counts = Counter(question["perfil"] for question in questions)
    assert profile_counts == EXPECTED_PROFILES, f"Contagem inesperada: {profile_counts}"
    question_ids = [question["id"] for question in questions]
    assert len(question_ids) == len(set(question_ids)), "IDs de pergunta repetidos"
    for question in questions:
        check_question(question, chunks)

    # Normaliza CRLF para o hash não mudar entre Windows e Linux.
    gold_digest = sha256(GOLD_PATH.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    print(
        f"Corpus válido: {len(paths)} documentos, {len(chunks)} trechos, {len(questions)} perguntas"
    )
    print(f"Perfis: {dict(profile_counts)}")
    print(f"SHA-256 do gabarito (LF): {gold_digest}")


if __name__ == "__main__":
    main()
