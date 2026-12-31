from fastapi import FastAPI
from recsys import Recommender
app = FastAPI(); r = Recommender(); r.fit()

@app.get("/recommend")
def recommend(user_id: str, k: int = 10, explore: float = 0.1):
    return {"user_id": user_id, "items": r.recommend(user_id, min(max(k,1),20), explore)}
