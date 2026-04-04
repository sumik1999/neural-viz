from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from pydantic import BaseModel
from typing import Optional, Dict, Any, List
import json

from models.database import get_db, TrainingSession, User
from services.training import train_and_store_weights, get_cached_weights, invalidate_cache
from api.auth import get_current_user, require_admin

router = APIRouter()

class TrainingRequest(BaseModel):
    dataset: str
    num_layers: int
    epochs: int = 10
    batch_size: int = 32
    learning_rate: float = 0.001
    attention_type: str = "residual"

class TrainingResponse(BaseModel):
    session_id: int
    status: str
    message: str

@router.post("/train", response_model=TrainingResponse)
async def train_network(
    request: TrainingRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if request.dataset not in ["cifar10", "mnist"]:
        raise HTTPException(status_code=400, detail="Invalid dataset. Use 'cifar10' or 'mnist'")
    
    if request.num_layers < 1 or request.num_layers > 10:
        raise HTTPException(status_code=400, detail="Number of layers must be between 1 and 10")
    
    if request.attention_type not in ["vanilla", "residual"]:
        raise HTTPException(status_code=400, detail="Invalid attention_type. Use 'vanilla' or 'residual'")
    
    session = TrainingSession(
        dataset=request.dataset,
        num_layers=request.num_layers,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        status="training"
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    
    invalidate_cache(session.id)
    
    background_tasks.add_task(
        train_and_store_weights,
        session_id=session.id,
        dataset=request.dataset,
        num_layers=request.num_layers,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        attention_type=request.attention_type
    )
    
    return TrainingResponse(
        session_id=session.id,
        status="training",
        message=f"Training started for {request.dataset} with {request.num_layers} attention layers"
    )

@router.get("/weights/{session_id}")
async def get_weights(session_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    cached_weights = get_cached_weights(session_id)
    if cached_weights is not None:
        return {"session_id": session_id, "weights": cached_weights, "cached": True}
    
    session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Training session not found")
    
    if session.status != "completed":
        raise HTTPException(status_code=400, detail=f"Training {session.status}")
    
    weights = session.weights
    if weights:
        weights = convert_weights_for_json(weights)
    
    return {"session_id": session_id, "weights": weights, "cached": False}

@router.get("/weights/{session_id}/layer/{layer_idx}")
async def get_layer_weights(session_id: int, layer_idx: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Training session not found")
    
    if session.status != "completed":
        raise HTTPException(status_code=400, detail=f"Training {session.status}")
    
    if not session.weights:
        raise HTTPException(status_code=404, detail="No weights found")
    
    layer_weights = get_layer_weights_by_index(session.weights, layer_idx, session.num_layers)
    return {"session_id": session_id, "layer_idx": layer_idx, "weights": layer_weights}

@router.get("/sessions")
async def list_sessions(db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    sessions = db.query(TrainingSession).order_by(TrainingSession.created_at.desc()).all()
    return {"sessions": [s.to_dict() for s in sessions]}

@router.get("/sessions/{session_id}")
async def get_session(session_id: int, db: Session = Depends(get_db), current_user: User = Depends(get_current_user)):
    session = db.query(TrainingSession).filter(TrainingSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Training session not found")
    return session.to_dict()

def convert_weights_for_json(weights):
    if isinstance(weights, dict):
        result = {}
        for key, value in weights.items():
            if isinstance(value, (list, tuple)):
                result[key] = [float(v) for v in value]
            elif hasattr(value, 'tolist'):
                result[key] = value.tolist()
            else:
                result[key] = value
        return result
    return weights

def get_layer_weights_by_index(weights: Dict, layer_idx: int, total_layers: int) -> Dict:
    layer_weights = {}
    attention_prefix = f"attention_layers.{layer_idx}."
    
    for key, value in weights.items():
        if attention_prefix in key:
            layer_key = key.replace(attention_prefix, "")
            if hasattr(value, 'tolist'):
                layer_weights[layer_key] = value.tolist()
            else:
                layer_weights[layer_key] = value
    
    if layer_idx == 0:
        for key, value in weights.items():
            if "conv" in key or "bn" in key or "fc_in" in key or "fc_out" in key:
                if hasattr(value, 'tolist'):
                    layer_weights[key] = value.tolist()
                else:
                    layer_weights[key] = value
    
    return layer_weights
