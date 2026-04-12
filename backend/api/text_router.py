from fastapi import APIRouter, Depends, HTTPException, BackgroundTasks
from sqlalchemy.orm import Session
from pydantic import BaseModel

from models.database import get_db, TextTrainingSession, User
from api.auth import get_current_user

router = APIRouter()


class TextTrainRequest(BaseModel):
    n_embd: int = 512
    n_head: int = 8
    n_layer: int = 4
    epochs: int = 5
    learning_rate: float = 3e-4
    batch_size: int = 64
    experiment_type: int = 1


class TextTrainResponse(BaseModel):
    session_id: int
    status: str
    message: str


EXPERIMENT_NAMES = {
    1: "Vanilla Text Transformer",
    2: "Residual + LayerNorm Text Transformer",
    3: "Differential Text Transformer",
    4: "MTG-inspired Text Transformer",
}


@router.post("/text/train", response_model=TextTrainResponse)
async def train_text(
    request: TextTrainRequest,
    background_tasks: BackgroundTasks,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    if request.experiment_type not in [1, 2, 3, 4]:
        raise HTTPException(status_code=400, detail="experiment_type must be 1-4")
    if request.n_layer < 1 or request.n_layer > 10:
        raise HTTPException(status_code=400, detail="n_layer must be between 1 and 10")
    if request.n_embd % request.n_head != 0:
        raise HTTPException(status_code=400, detail="n_embd must be divisible by n_head")

    config_hash = TextTrainingSession.compute_config_hash(
        experiment_type=request.experiment_type,
        n_embd=request.n_embd,
        n_head=request.n_head,
        n_layer=request.n_layer,
        epochs=request.epochs,
        learning_rate=request.learning_rate,
        batch_size=request.batch_size,
    )

    cached_session = (
        db.query(TextTrainingSession)
        .filter(TextTrainingSession.config_hash == config_hash, TextTrainingSession.status == "completed")
        .order_by(TextTrainingSession.created_at.desc())
        .first()
    )

    session = TextTrainingSession(
        dataset="lyrics",
        num_layers=request.n_layer,
        epochs=request.epochs,
        batch_size=request.batch_size,
        learning_rate=request.learning_rate,
        experiment_type=request.experiment_type,
        n_embd=request.n_embd,
        n_head=request.n_head,
        config_hash=config_hash,
        status="training",
    )
    db.add(session)
    db.commit()
    db.refresh(session)

    if cached_session:
        session.graph_data = cached_session.graph_data
        session.final_metrics = cached_session.final_metrics
        session.status = "completed"
        db.commit()
        return TextTrainResponse(
            session_id=session.id,
            status="cached",
            message=f"Cache hit: {EXPERIMENT_NAMES[request.experiment_type]} (session {cached_session.id})",
        )

    background_tasks.add_task(
        _run_text_training,
        session_id=session.id,
        experiment_type=request.experiment_type,
        n_embd=request.n_embd,
        n_head=request.n_head,
        n_layer=request.n_layer,
        epochs=request.epochs,
        learning_rate=request.learning_rate,
        batch_size=request.batch_size,
    )

    return TextTrainResponse(
        session_id=session.id,
        status="training",
        message=f"Training started: {EXPERIMENT_NAMES[request.experiment_type]}",
    )


@router.get("/text/sessions/{session_id}/graphs")
async def get_text_graph_data(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(TextTrainingSession).filter(TextTrainingSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Text training session not found")
    if session.status != "completed":
        raise HTTPException(status_code=400, detail=f"Training {session.status}")
    if not session.graph_data:
        raise HTTPException(status_code=404, detail="No graph data found")
    return {
        "session_id": session_id,
        "experiment_type": session.experiment_type,
        "graph_data": session.graph_data,
        "final_metrics": session.final_metrics,
    }


@router.get("/text/sessions/{session_id}")
async def get_text_session(
    session_id: int,
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    session = db.query(TextTrainingSession).filter(TextTrainingSession.id == session_id).first()
    if not session:
        raise HTTPException(status_code=404, detail="Text training session not found")
    return session.to_dict()


@router.get("/text/sessions")
async def list_text_sessions(
    db: Session = Depends(get_db),
    current_user: User = Depends(get_current_user),
):
    sessions = db.query(TextTrainingSession).order_by(TextTrainingSession.created_at.desc()).all()
    return {"sessions": [s.to_dict() for s in sessions]}


def _run_text_training(
    session_id: int,
    experiment_type: int = 1,
    n_embd: int = 512,
    n_head: int = 8,
    n_layer: int = 4,
    epochs: int = 5,
    learning_rate: float = 3e-4,
    batch_size: int = 64,
):
    from models.database import SessionLocal
    from services.text_training import run_text_training

    db = SessionLocal()
    try:
        session = db.query(TextTrainingSession).filter(TextTrainingSession.id == session_id).first()
        if not session:
            return

        result = run_text_training(
            experiment_type=experiment_type,
            n_embd=n_embd,
            n_head=n_head,
            n_layer=n_layer,
            epochs=epochs,
            learning_rate=learning_rate,
            batch_size=batch_size,
        )

        session.graph_data = result["graph_data"]
        session.final_metrics = result["final_metrics"]
        session.status = "completed"
        db.commit()
        print(f"[Text Training] Session {session_id} completed.")

    except Exception as e:
        session = db.query(TextTrainingSession).filter(TextTrainingSession.id == session_id).first()
        if session:
            session.status = "failed"
            db.commit()
        print(f"[Text Training] Session {session_id} failed: {str(e)}")
        import traceback
        traceback.print_exc()
    finally:
        db.close()
