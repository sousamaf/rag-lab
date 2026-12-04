from rag_lab.contracts import Envelope
from rag_lab.modules.multi_query import MultiQuery


def test_multi_query_keeps_original_and_adds_distinct_reformulations(services):
    question = "O que é RAG?"
    payload = Envelope(question=question, queries=[question]).model_dump()

    result = MultiQuery().run(payload, services)

    assert result["queries"] == [
        question,
        "Como documentos são recuperados?",
    ]
    assert services.providers.calls[0][1] == question
    prompt = services.providers.calls[0][0]
    assert "em até 3 versões" in prompt
    assert "Preserve o sentido, o escopo e as entidades" in prompt
    assert "somente as reformulações" in prompt
    assert "sem preâmbulo" in prompt


def test_multi_query_limits_and_cleans_generated_lines(services):
    question = "Como funciona a busca?"
    payload = Envelope(question=question, queries=[question]).model_dump()
    services.settings.pipeline.expanded_queries = 2
    services.providers.chat = lambda system, user: (
        "1. Busca lexical?\n- Busca vetorial?\n3. Busca lexical?\n4. Ignorada?"
    )

    result = MultiQuery().run(payload, services)

    assert result["queries"] == [
        question,
        "Busca lexical?",
        "Busca vetorial?",
    ]
