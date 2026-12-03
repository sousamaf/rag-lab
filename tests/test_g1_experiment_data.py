from pathlib import Path

import yaml

ROOT = Path(__file__).resolve().parents[1]


def test_g1_golden_snippets_match_corpus_chunks():
    gold_path = ROOT / "experiments" / "g1" / "perguntas_gabarito.yaml"
    gold = yaml.safe_load(gold_path.read_text(encoding="utf-8"))
    corpus_dir = ROOT / gold["meta"]["corpus_dir"]
    corpus_texts = [
        (corpus_dir / filename).read_text(encoding="utf-8")
        for filename in gold["meta"]["corpus_files"]
    ]

    for question in gold["perguntas"]:
        for relevant_chunk in question["trechos_relevantes"]:
            assert any(relevant_chunk in text for text in corpus_texts)
