#!/usr/bin/env python3
"""AMOS Backend - FastAPI Application"""

import logging
import os
from functools import lru_cache
from pathlib import Path

from fastapi import Depends, FastAPI, HTTPException, status
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from dotenv import load_dotenv
from pydantic import BaseModel, Field
from pydantic_settings import BaseSettings
from sqlmodel import Field as SQLModelField, SQLModel
from enum import Enum
from datetime import datetime, timezone

from database import engine, SessionLocal

import sys
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from ambos_backend.memory_manager import get_memory_repository
from settings_routes import router as settings_router

PROJECT_ROOT = Path(__file__).resolve().parent.parent
load_dotenv(PROJECT_ROOT / ".env", override=False)

logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s - %(name)s - %(levelname)s - %(message)s",
)
logger = logging.getLogger(__name__)


class Settings(BaseSettings):
    """Application settings from environment variables"""

    APP_NAME: str = "AMOS"
    APP_VERSION: str = "0.1.0"
    DEBUG: bool = False
    API_PREFIX: str = "/api/v1"

    DATABASE_URL: str = "sqlite:///./data/amos.db"
    WORKSPACE_PATH: str = str(Path.cwd() / "workspace")

    LLM_API_KEY: str | None = Field(default=None, alias="API_KEY")
    LLM_BASE_URL: str | None = Field(default=None, alias="BASE_URL")
    API_KEY: str | None = Field(default=None, alias="API_KEY")
    BASE_URL: str | None = Field(default=None, alias="BASE_URL")
    LLM_PROVIDER: str = Field(default="ollama", alias="LLM_PROVIDER")
    MODEL_NAME: str = Field(default="qwen3:8b", alias="MODEL_NAME")

    model_config = {"env_file": ".env", "env_file_encoding": "utf-8", "extra": "ignore"}


settings = Settings()


class HealthResponse(BaseModel):
    """Health check response"""

    status: str
    version: str
    database: str
    workspace: str


class TaskStatus(str, Enum):
    PENDING = "pending"
    RUNNING = "running"
    WAITING_FOR_APPROVAL = "waiting_for_approval"
    COMPLETED = "completed"
    FAILED = "failed"
    CANCELLED = "cancelled"


# Create FastAPI app
app = FastAPI(
    title="AMOS API",
    version=settings.APP_VERSION,
    debug=settings.DEBUG,
    openapi_url=f"{settings.API_PREFIX}/openapi.json",
    docs_url=f"{settings.API_PREFIX}/docs",
    redoc_url=f"{settings.API_PREFIX}/redoc",
)

# CORS middleware for frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["http://localhost:3000", "http://localhost:5173"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)


def get_db():
    """Database session dependency"""
    db = SessionLocal()
    try:
        yield db
    finally:
        db.close()


@app.get("/health", response_model=HealthResponse, summary="Health check")
async def health_check():
    """Health check endpoint for monitoring"""
    db_status = "ok"
    try:
        result = engine.connect()
        result.close()
    except Exception:
        db_status = "error"

    workspace_exists = Path(settings.WORKSPACE_PATH).exists()

    return HealthResponse(
        status="healthy" if db_status == "ok" else "degraded",
        version=settings.APP_VERSION,
        database=db_status,
        workspace="ready" if workspace_exists else "not_created",
    )


@app.get("/", include_in_schema=False)
async def frontend():
    return FileResponse(PROJECT_ROOT / "ambos_frontend" / "index.html")


@app.get("/api/config", summary="Get application configuration")
async def get_config():
    """Get current application configuration"""
    return {
        "appName": settings.APP_NAME,
        "version": settings.APP_VERSION,
        "debug": settings.DEBUG,
        "workspacePath": settings.WORKSPACE_PATH,
        "projectRoot": str(PROJECT_ROOT),
        "llmConfigured": settings.LLM_API_KEY is not None,
        "databaseUrl": "sqlite" if "sqlite" in settings.DATABASE_URL else "other",
    }


# Create database tables
SQLModel.metadata.create_all(engine)
logger.info("Database tables created")

# Create workspace directory
workspace = Path(settings.WORKSPACE_PATH)
if not workspace.exists():
    workspace.mkdir(parents=True)
    logger.info(f"Created workspace directory: {workspace}")

# Include task router
from api import router as task_router
app.include_router(task_router)

# Include memory routes
from memory_routes import router as memory_router
app.include_router(memory_router)
app.include_router(settings_router)




@app.on_event("startup")
async def on_startup():
    """Initialize application on startup"""
    logger.info(f"Starting {settings.APP_NAME} v{settings.APP_VERSION}")
    from sqlmodel import Session
    from task_manager import recover_interrupted_tasks

    with Session(engine) as session:
        recovered = recover_interrupted_tasks(session)
    if recovered:
        logger.warning("Marked %d interrupted task(s) as failed", recovered)


@app.on_event("shutdown")
async def on_shutdown():
    """Cleanup on shutdown"""
    logger.info(f"Shutting down {settings.APP_NAME}")

# Mount static frontend at /app
app.mount("/app", StaticFiles(directory=str(PROJECT_ROOT / "ambos_frontend"), html=True), name="frontend")


if __name__ == "__main__":
    import uvicorn

    uvicorn.run(
        app,
        host="127.0.0.1",
        port=8000,
        reload=settings.DEBUG,
    )