"""Confere a segmentação e as referências do gabarito G3 sem consultar modelos ou banco."""

from __future__ import annotations

from collections import Counter
from hashlib import sha256
from pathlib import Path

import yaml

from rag_lab.ingestion import iter_document_chunks

ROOT = Path(__file__).resolve().parent
CORPUS = ROOT / "corpus"
GABARITO = ROOT / "perguntas_gabarito.yaml"
PERFIS = {"literal": 5, "semantica": 5, "composta": 16, "sem_resposta": 4}


def main() -> None:
    files = sorted(CORPUS.glob("*.md"))
    assert len(files) == 12, f"Esperados 12 documentos; encontrados {len(files)}"

    chunks = {
        f"{chunk.source}:{chunk.position}": chunk.text
        for document in iter_document_chunks(CORPUS, max_chars=1000)
        for chunk in document
    }
    for path in files:
        lines = [line.strip() for line in path.read_text(encoding="utf-8").splitlines()]
        assert lines and all(lines), f"Linha vazia em {path.name}"
        segmented = [chunks[f"{path.name}:{i}"] for i in range(len(lines))]
        assert segmented == lines, f"Segmentação diferente das linhas em {path.name}"

    data = yaml.safe_load(GABARITO.read_text(encoding="utf-8"))
    questions = data["perguntas"]
    counts = Counter(q["perfil"] for q in questions)
    assert len(questions) == 30 and counts == PERFIS, f"Contagem inesperada: {counts}"
    ids = [q["id"] for q in questions]
    assert len(ids) == len(set(ids)), "IDs de pergunta repetidos"

    for q in questions:
        label = q["id"]
        assert q["pergunta"].strip() and q["deve_conter"], label
        parts = q["partes"]
        expected = q["relevantes"]
        actual = [reference for part in parts for reference in part]
        assert all(part for part in parts), f"Parte vazia em {label}"
        assert len(actual) == len(set(actual)), f"Trecho repetido em {label}"
        assert set(actual) == set(expected), f"Partes e relevantes divergem em {label}"
        assert all(reference in chunks for reference in actual), f"Trecho inexistente em {label}"
        if q["perfil"] == "composta":
            assert len(parts) >= 2, f"Pergunta composta sem partes suficientes: {label}"
            sources = {reference.rsplit(":", 1)[0] for reference in actual}
            assert len(sources) >= 2, f"Pergunta composta em um só documento: {label}"
        if q["perfil"] == "sem_resposta":
            assert not parts and not expected, f"Sem resposta com evidência em {label}"

    digest = sha256(GABARITO.read_bytes().replace(b"\r\n", b"\n")).hexdigest()
    print(
        f"Corpus válido: {len(files)} documentos, {len(chunks)} trechos, "
        f"{len(questions)} perguntas"
    )
    print(f"Perfis: {dict(counts)}")
    print(f"SHA-256 do gabarito (LF): {digest}")


if __name__ == "__main__":
    main()
