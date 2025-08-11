from sqlalchemy import Column, Integer, String, DateTime, Boolean
from datetime import datetime
from .base import Base, get_session

class ModelPath(Base):
    """Model for storing ML model names and their file paths"""
    __tablename__ = 'model_paths'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    name = Column(String, nullable=False, unique=True)
    path = Column(String, nullable=False)
    description = Column(String, nullable=True)
    is_active = Column(Boolean, default=False)
    created_at = Column(DateTime, default=datetime.utcnow)
    updated_at = Column(DateTime, default=datetime.utcnow, onupdate=datetime.utcnow)

def add_model_path(name: str, path: str, description: str = None, is_active: bool = False):
    """Add a new model path to the database"""
    session = get_session()
    
    # If setting this model as active, deactivate all others
    if is_active:
        session.query(ModelPath).update({ModelPath.is_active: False})
    
    model_path = ModelPath(
        name=name,
        path=path,
        description=description,
        is_active=is_active
    )
    
    session.add(model_path)
    session.commit()
    model_id = model_path.id
    session.close()
    
    return model_id

def get_model_paths():
    """Retrieve all model paths from the database"""
    session = get_session()
    results = session.query(ModelPath).order_by(ModelPath.created_at.desc()).all()
    session.close()
    return results

def get_active_model():
    """Get the currently active model path"""
    session = get_session()
    active_model = session.query(ModelPath).filter(ModelPath.is_active == True).first()
    session.close()
    return active_model

def set_active_model(model_id: int):
    """Set a model as active by its ID"""
    session = get_session()
    
    # Deactivate all models
    session.query(ModelPath).update({ModelPath.is_active: False})
    
    # Activate the specified model
    model = session.query(ModelPath).filter(ModelPath.id == model_id).first()
    if model:
        model.is_active = True
        model.updated_at = datetime.utcnow()
        session.commit()
        success = True
    else:
        success = False
    
    session.close()
    return success

def remove_model_path(model_id: int):
    """Remove a model path by its ID"""
    session = get_session()
    model = session.query(ModelPath).filter(ModelPath.id == model_id).first()
    
    if model:
        session.delete(model)
        session.commit()
        success = True
    else:
        success = False
    
    session.close()
    return success