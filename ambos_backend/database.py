from pathlib import Path
from sqlmodel import SQLModel, create_engine
from sqlalchemy.orm import sessionmaker

DATABASE_PATH = Path("data")
DATABASE_PATH.mkdir(parents=True, exist_ok=True)

engine = create_engine(
    "sqlite:///./data/amos.db",
    connect_args={"check_same_thread": False},
    pool_size=10,
    max_overflow=20,
    pool_pre_ping=True,
)
# WAL: readers don't block the writer — two backends share this file
with engine.connect() as _conn:
    _conn.exec_driver_sql("PRAGMA journal_mode=WAL")
SessionLocal = sessionmaker(autocommit=False, autoflush=False, bind=engine)
