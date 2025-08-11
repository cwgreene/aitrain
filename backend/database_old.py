from sqlalchemy import create_engine, Column, Integer, String, DateTime, Boolean
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from datetime import datetime
from pathlib import Path

# Database setup
Base = declarative_base()

class ImageSubmission(Base):
    """Model for recording image submissions"""
    __tablename__ = 'image_submissions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filepath = Column(String, nullable=False)
    submission_date = Column(DateTime, nullable=False)
    label = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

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

def get_db_path():
    """Get the path to the SQLite database file"""
    backend_dir = Path(__file__).parent
    return f"sqlite:///{backend_dir}/image_submissions.db"

def init_database():
    """Initialize the SQLite database and create tables"""
    engine = create_engine(get_db_path())
    Base.metadata.create_all(engine)
    print(f"Database initialized at: {get_db_path()}")
    return engine

def get_session():
    """Get a database session"""
    engine = create_engine(get_db_path())
    Session = sessionmaker(bind=engine)
    return Session()

def record_image_submission(filepath: str, label: int = None):
    """Record a new image submission in the database"""
    session = get_session()
    
    submission = ImageSubmission(
        filepath=filepath,
        submission_date=datetime.now(),
        label=label
    )
    
    session.add(submission)
    session.commit()
    submission_id = submission.id
    session.close()
    
    return submission_id

def get_submissions(limit: int = None):
    """Retrieve image submissions from the database"""
    session = get_session()
    
    query = session.query(ImageSubmission).order_by(ImageSubmission.submission_date.desc())
    
    if limit:
        query = query.limit(limit)
    
    results = query.all()
    session.close()
    
    return results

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

if __name__ == "__main__":
    # Initialize database when run directly
    init_database()