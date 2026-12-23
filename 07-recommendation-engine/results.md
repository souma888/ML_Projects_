# Recommendation Engine results

Across three chronological windows (71 eligible user-window pairs), popularity averaged 0.114 NDCG@10 with 2.6% catalog coverage. Unshrunk cosine averaged 0.178 NDCG@10 with 4.6% coverage. With shrinkage, the averages were 0.169 and 3.5%. The evaluation excludes future likes from users with no prior history or movies outside the candidate catalog; the notebook shows those counts.

[Open the notebook](recommendation_engine.ipynb) for the split, model comparisons, and detailed output.
