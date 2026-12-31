# E-Commerce Product Recommendation Engine

Candidates (co-occurrence, TF-IDF similarity, popularity, user history) -> LightGBM LambdaMART ranking -> category cap and epsilon-greedy exploration -> FastAPI.

## Results (synthetic data, time-based split, 456 test users)
| Model | Recall@10 | NDCG@10 |
|---|---|---|
| Popularity baseline | 0.332 | 0.206 |
| Hybrid + LightGBM | 0.361 | 0.240 |

## Run
    pip install -r requirements.txt
    python recsys.py          # trains, evaluates, writes demo.html
    uvicorn app:app           # then open /recommend?user_id=U001

## Limitations and next steps
Synthetic data; TF-IDF instead of FAISS (only 300 items); static demo page instead of React; no A/B simulator.
