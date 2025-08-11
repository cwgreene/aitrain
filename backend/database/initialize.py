#!/usr/bin/env python3
"""
Database initialization script for MNIST backend
"""

from .base import init_database

def main():
    """Initialize database when run directly"""
    init_database()
    print("Database tables created successfully!")

if __name__ == "__main__":
    main()