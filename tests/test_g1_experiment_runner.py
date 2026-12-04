from experiments.g1.rodar import query_stats, ranking_metrics, summarize


def test_g1_ranking_metrics_match_gold_snippets_without_case_or_accent_sensitivity():
    ranking = [
        {"text": "Outro trecho sem relação."},
        {"text": "Embeddings representam textos como vetores numericos."},
        {"text": "TF-IDF and BM25 are lexical methods."},
    ]

    metrics = ranking_metrics(
        ranking,
        [
            "embeddings representam textos como vetores numéricos",
            "TF-IDF and BM25 are lexical methods",
        ],
        ks=(1, 2),
    )

    assert metrics == {
        "recall@1": 0.0,
        "recall@2": 0.5,
        "mrr": 0.5,
        "first_rank": 2,
    }


def test_g1_query_stats_report_reformulation_count_and_overlap():
    stats = query_stats(
        [
            "Como o RAG recupera documentos?",
            "Como o RAG busca documentos?",
            "Como o RAG busca documentos?",
        ]
    )

    assert stats["reformulations"] == 2
    assert stats["unique_reformulations"] == 1
    assert stats["mean_jaccard_with_original"] is not None
    assert stats["mean_pairwise_jaccard"] == 1.0


def test_g1_summary_separates_answerable_retrieval_and_cost_records():
    records = [
        {
            "variant": "baseline",
            "responder": True,
            "recall@1": 1.0,
            "recall@3": 1.0,
            "recall@5": 1.0,
            "recall@10": 1.0,
            "mrr": 1.0,
            "wall_ms": 10.0,
            "calls": {"chat_calls": 1},
            "query_stats": {
                "reformulations": 0,
                "mean_jaccard_with_original": None,
                "mean_pairwise_jaccard": None,
            },
        },
        {
            "variant": "multi_query",
            "responder": True,
            "recall@1": 0.0,
            "recall@3": 1.0,
            "recall@5": 1.0,
            "recall@10": 1.0,
            "mrr": 0.5,
            "wall_ms": 20.0,
            "calls": {"chat_calls": 2},
            "query_stats": {
                "reformulations": 2,
                "mean_jaccard_with_original": 0.4,
                "mean_pairwise_jaccard": 0.6,
            },
        },
    ]

    summary = summarize(records)

    assert summary["baseline"]["mrr"] == 1.0
    assert summary["multi_query"]["mrr"] == 0.5
    assert summary["multi_query"]["mean_chat_calls"] == 2
    assert summary["multi_query"]["mean_reformulations"] == 2
