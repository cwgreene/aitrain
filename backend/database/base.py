from sqlalchemy import create_engine
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker
from pathlib import Path

# Database setup
Base = declarative_base()

def get_db_path():
    """Get the path to the SQLite database file"""
    backend_dir = Path(__file__).parent.parent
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