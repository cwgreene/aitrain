from sqlalchemy import create_engine, Column, Integer, String, DateTime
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

if __name__ == "__main__":
    # Initialize database when run directly
    init_database()