import torch
import time
from typing import Optional, Dict

from models.database import SessionLocal, TrainingSession
from models.training import create_model, train_model, AttentionType
from models.attention_net import get_dataloader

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
    dataset: str,
    num_layers: int,
    epochs: int,
    batch_size: int,
    learning_rate: float,
    attention_type: str = "residual"
):
    db = SessionLocal()
    try:
        session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
        if not session:
            return
        
        device = "cuda" if torch.cuda.is_available() else "cpu"
        
        attn_type = AttentionType.RESIDUAL if attention_type == "residual" else AttentionType.VANILLA
        model = create_model(attn_type, num_layers=num_layers, dataset=dataset)
        train_loader, test_loader = get_dataloader(dataset, batch_size)
        
        history = train_model(
            model=model,
            train_loader=train_loader,
            test_loader=test_loader,
            epochs=epochs,
            learning_rate=learning_rate,
            device=device
        )
        
        weights = model.get_weights()
        weights_serializable = {}
        for key, value in weights.items():
            if hasattr(value, 'tolist'):
                weights_serializable[key] = value.tolist()
            else:
                weights_serializable[key] = value
        
        session.weights = weights_serializable
        session.training_history = history
        session.status = "completed"
        db.commit()
        
        cache_weights(session_id, weights_serializable)
        
    except Exception as e:
        session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
        if session:
            session.status = "failed"
            db.commit()
        print(f"Training failed: {str(e)}")
    finally:
        db.close()
