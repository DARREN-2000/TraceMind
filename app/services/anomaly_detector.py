from collections import defaultdict
from statistics import mean, pstdev


def detect_anomalies(rows: list[tuple[int, str, float, float]]) -> list[dict]:
    by_model = defaultdict(list)
    for trace_id, model, hallucination, quality in rows:
        by_model[model].append((trace_id, hallucination, quality))

    anomalies: list[dict] = []
    for model, entries in by_model.items():
        hallucinations = [v[1] for v in entries]
        qualities = [v[2] for v in entries]
        h_mean, h_std = mean(hallucinations), max(pstdev(hallucinations), 0.0001)
        q_mean, q_std = mean(qualities), max(pstdev(qualities), 0.0001)

        for trace_id, h_score, q_score in entries:
            if (h_score - h_mean) / h_std > 2:
                anomalies.append(
                    {
                        "trace_id": trace_id,
                        "model": model,
                        "issue": "hallucination_spike",
                        "score": round(h_score, 4),
                        "baseline": round(h_mean, 4),
                    }
                )
            if (q_mean - q_score) / q_std > 2:
                anomalies.append(
                    {
                        "trace_id": trace_id,
                        "model": model,
                        "issue": "quality_drop",
                        "score": round(q_score, 4),
                        "baseline": round(q_mean, 4),
                    }
                )

    return anomalies
