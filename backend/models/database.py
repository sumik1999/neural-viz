from sqlalchemy import create_engine, Column, Integer, String, Float, DateTime, JSON, Text, Boolean, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
import hashlib
import json
import os

Base = declarative_base()

class User(Base):
    __tablename__ = "users"

    id = Column(Integer, primary_key=True, autoincrement=True)
    username = Column(String(50), unique=True, nullable=False, index=True)
    hashed_password = Column(String(255), nullable=False)
    role = Column(String(20), nullable=False, default="user")
    is_active = Column(Boolean, default=True)
    created_at = Column(DateTime, default=datetime.utcnow)

    def to_dict(self):
        return {
            "id": self.id,
            "username": self.username,
            "role": self.role,
            "is_active": self.is_active,
            "created_at": self.created_at.isoformat() if self.created_at else None,
        }

class TrainingSession(Base):
    __tablename__ = "training_sessions"
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset = Column(String(50), nullable=False)
    num_layers = Column(Integer, nullable=False)
    epochs = Column(Integer, default=10)
    batch_size = Column(Integer, default=32)
    learning_rate = Column(Float, default=0.001)
    experiment_type = Column(Integer, default=1)
    n_embd = Column(Integer, default=128)
    n_head = Column(Integer, default=4)
    weights = Column(JSON, nullable=True)
    training_history = Column(JSON, nullable=True)
    graph_data = Column(JSON, nullable=True)
    final_metrics = Column(JSON, nullable=True)
    config_hash = Column(String(64), nullable=True, index=True)
    status = Column(String(20), default="pending")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    @staticmethod
    def compute_config_hash(dataset, experiment_type, n_embd, n_head, n_layer, epochs, learning_rate, batch_size):
        config = {
            "dataset": dataset,
            "experiment_type": experiment_type,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "epochs": epochs,
            "learning_rate": str(learning_rate),
            "batch_size": batch_size,
        }
        raw = json.dumps(config, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def to_dict(self):
        return {
            "id": self.id,
            "dataset": self.dataset,
            "num_layers": self.num_layers,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "experiment_type": self.experiment_type,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "weights": self.weights,
            "training_history": self.training_history,
            "graph_data": self.graph_data,
            "final_metrics": self.final_metrics,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None
        }

DATABASE_URL = os.getenv("DATABASE_URL", "sqlite:///./neural_viz.db")
engine = create_engine(DATABASE_URL, connect_args={"check_same_thread": False})
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)

def init_db():
    Base.metadata.create_all(bind=engine)

def get_db():
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()

class TextTrainingSession(Base):
    __tablename__ = "text_training_sessions"

    id = Column(Integer, primary_key=True, autoincrement=True)
    dataset = Column(String(50), default="lyrics")
    num_layers = Column(Integer, nullable=False)
    epochs = Column(Integer, default=5)
    batch_size = Column(Integer, default=64)
    learning_rate = Column(Float, default=3e-4)
    experiment_type = Column(Integer, default=1)
    n_embd = Column(Integer, default=512)
    n_head = Column(Integer, default=8)
    graph_data = Column(JSON, nullable=True)
    final_metrics = Column(JSON, nullable=True)
    config_hash = Column(String(64), nullable=True, index=True)
    status = Column(String(20), default="pending")
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

    @staticmethod
    def compute_config_hash(experiment_type, n_embd, n_head, n_layer, epochs, learning_rate, batch_size):
        config = {
            "domain": "text",
            "experiment_type": experiment_type,
            "n_embd": n_embd,
            "n_head": n_head,
            "n_layer": n_layer,
            "epochs": epochs,
            "learning_rate": str(learning_rate),
            "batch_size": batch_size,
        }
        raw = json.dumps(config, sort_keys=True)
        return hashlib.sha256(raw.encode()).hexdigest()

    def to_dict(self):
        return {
            "id": self.id,
            "dataset": self.dataset,
            "num_layers": self.num_layers,
            "epochs": self.epochs,
            "batch_size": self.batch_size,
            "learning_rate": self.learning_rate,
            "experiment_type": self.experiment_type,
            "n_embd": self.n_embd,
            "n_head": self.n_head,
            "graph_data": self.graph_data,
            "final_metrics": self.final_metrics,
            "status": self.status,
            "created_at": self.created_at.isoformat() if self.created_at else None,
            "updated_at": self.updated_at.isoformat() if self.updated_at else None,
        }
