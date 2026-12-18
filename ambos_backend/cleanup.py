#!/usr/bin/env python3
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))

from pathlib import Path
import database
from sqlmodel import SQLModel, text

engine = database.engine
SQLModel.metadata.create_all(engine)

with engine.connect() as conn:
    # Mark running tasks as failed to free slots
    conn.execute(text("UPDATE tasks SET status = 'failed' WHERE status = 'running'"))
    # Mark pending tasks as failed
    conn.execute(text("UPDATE tasks SET status = 'failed' WHERE status = 'pending'"))
    conn.commit()
print('Cleaned up tasks')