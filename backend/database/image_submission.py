from sqlalchemy import Column, Integer, String, DateTime
from datetime import datetime
from .base import Base, get_session

class ImageSubmission(Base):
    """Model for recording image submissions"""
    __tablename__ = 'image_submissions'
    
    id = Column(Integer, primary_key=True, autoincrement=True)
    filepath = Column(String, nullable=False)
    submission_date = Column(DateTime, nullable=False)
    label = Column(Integer, nullable=True)
    created_at = Column(DateTime, default=datetime.utcnow)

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