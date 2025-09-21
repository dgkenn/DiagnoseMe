from fastapi import Request
from fastapi.responses import JSONResponse
from fastapi.exceptions import RequestValidationError
from starlette.exceptions import HTTPException as StarletteHTTPException
from .contract import build_error_bundle

def add_handlers(app):
    @app.exception_handler(RequestValidationError)
    async def on_validation(request: Request, exc: RequestValidationError):
        bundle = build_error_bundle(
            {"request_id":"n/a","model_version":"mvp_v1.0","processing_time_ms":0},
            "api","BAD_PAYLOAD", str(exc), False, {}
        )
        return JSONResponse(bundle.dict(), status_code=400)

    @app.exception_handler(StarletteHTTPException)
    async def on_http(request: Request, exc: StarletteHTTPException):
        bundle = build_error_bundle(
            {"request_id":"n/a","model_version":"mvp_v1.0","processing_time_ms":0},
            "api","HTTP_ERROR", str(exc.detail), False, {}
        )
        return JSONResponse(bundle.dict(), status_code=exc.status_code)

    @app.middleware("http")
    async def wrap_unhandled(request: Request, call_next):
        try:
            return await call_next(request)
        except Exception as e:
            bundle = build_error_bundle(
                {"request_id":"n/a","model_version":"mvp_v1.0","processing_time_ms":0},
                "api","UNHANDLED", str(e), True, {}
            )
            return JSONResponse(bundle.dict(), status_code=503)