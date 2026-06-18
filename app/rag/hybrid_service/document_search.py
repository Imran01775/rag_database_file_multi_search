from app.rag.embedding_service import create_embedding
from sentence_transformers.util import cos_sim
from rank_bm25 import BM25Okapi


class Document_Search:

    def get_search_data(chunks: [], question: str, vector_weight: float, keyword_wight: float,
                        vector_keyword_threshold_limit: float,
                        limit: int):
        chunk_embedding = create_embedding(chunks)
        question_embedding = create_embedding(question)
        vector_scores = cos_sim(
            question_embedding,
            chunk_embedding
        )[0]

        tokenized_chunks = [
            chunk.split()
            for chunk in chunks
        ]

        bm25 = BM25Okapi(
            tokenized_chunks
        )

        keyword_scores = bm25.get_scores(
            question.split()
        )

        max_bm25 = max(keyword_scores)

        normalized_bm25 = [
            score / max_bm25
            for score in keyword_scores
        ]
        reranked = []
        for i, chunk in enumerate(chunks):
            hybrid_score = (
                    vector_scores[i] * vector_weight +
                    normalized_bm25[i] * keyword_wight

            )
            if float(hybrid_score) > vector_keyword_threshold_limit:
                reranked.append({
                    "comment": chunk,
                    "score": float(f"{float(hybrid_score):.4f}")
                })

        re_ranked_values = reranked[:limit]
        return re_ranked_values
