def recall_at_k(ranked_ids, relevant_id, k):
    return int(relevant_id in ranked_ids[:k])

def reciprocal_rank(ranked_ids, relevant_id):
    for rank, pid in enumerate(ranked_ids, start=1):
        if pid == relevant_id:
            return 1.0 / rank
    return 0.0

def evaluate(retriever, examples, k=5):
    recalls, rrs = [], []
    for ex in examples:
        results = retriever.search(ex["question"], k=k)
        ids = [r["passage_id"] for r in results]
        recalls.append(recall_at_k(ids, ex["passage_id"], k))
        rrs.append(reciprocal_rank(ids, ex["passage_id"]))
        n = len(examples)
        if n == 0:
            raise ValueError("Jeu d'evaluation vide")
    return {f"Recall@{k}": sum(recalls)/n, "MRR@k": sum(rrs)/n}