import torch
import time
from typing import Optional, Dict

from models.database import SessionLocal, TrainingSession
from services.vit_training import run_training

weight_cache: Dict[int, Dict] = {}
cache_timestamps: Dict[int, float] = {}
CACHE_TTL = 300


def invalidate_cache(session_id: int):
    if session_id in weight_cache:
        del weight_cache[session_id]
    if session_id in cache_timestamps:
        del cache_timestamps[session_id]


def get_cached_weights(session_id: int) -> Optional[Dict]:
    if session_id in weight_cache:
        timestamp = cache_timestamps.get(session_id, 0)
        if time.time() - timestamp < CACHE_TTL:
            return weight_cache[session_id]
    return None


def cache_weights(session_id: int, weights: Dict):
    weight_cache[session_id] = weights
    cache_timestamps[session_id] = time.time()


def train_and_store_weights(
    session_id: int,
    experiment_type: int = 1,
    dataset: str = "cifar10",
    n_embd: int = 128,
    n_head: int = 4,
    n_layer: int = 6,
    epochs: int = 5,
    learning_rate: float = 3e-4,
    batch_size: int = 128,
):
    db = SessionLocal()
    try:
        session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
        if not session:
            return

        result = run_training(
            experiment_type=experiment_type,
            dataset=dataset,
            n_embd=n_embd,
            n_head=n_head,
            n_layer=n_layer,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )

        session.weights = result["weights"]
        session.training_history = result["final_metrics"]
        session.graph_data = result["graph_data"]
        session.final_metrics = result["final_metrics"]
        session.status = "completed"
        db.commit()

        cache_weights(session_id, result["weights"])

        print(f"[Training] Session {session_id} completed successfully.")

    except Exception as e:
        session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
        if session:
            session.status = "failed"
            db.commit()
        print(f"[Training] Session {session_id} failed: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()
