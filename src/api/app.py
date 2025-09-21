from __future__ import annotations

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware

from src.api.routers import ddx_auditable, ddx_simple, health, case_management
from src.api.routes_case import router as case_router
from src.api.errors import add_handlers
from src.audit.middleware import AuditMiddleware
from src.config import get_settings
from src.ddx.pipeline import DdxPipeline

settings = get_settings()

app = FastAPI(
    title="DiagnoseME",
    version="0.1.0",
    description="Differential diagnosis engine for adult chest pain (educational use only).",
    contact={"name": "DiagnoseME", "url": "https://example.com"},
    docs_url="/docs",
    timeout=30,  # 30 second timeout for requests
    max_request_size=1048576,  # 1MB max request size
)

# Add audit middleware first (processes after CORS)
app.add_middleware(AuditMiddleware, enable_auto_tune=True)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,
    allow_methods=["*"],
    allow_headers=["*"],
)


@app.on_event("startup")
async def startup_event() -> None:
    app.state.ddx_pipeline = DdxPipeline()
    app.state.settings = settings


# Add error handlers before routers
add_handlers(app)

app.include_router(health.router)
app.include_router(case_router)  # Simple case reset functionality
app.include_router(case_management.router)
app.include_router(ddx_auditable.router)
app.include_router(ddx_simple.router)


@app.get("/", include_in_schema=False)
def root() -> dict[str, str]:
    return {"message": "DiagnoseME API", "docs": "/docs"}
