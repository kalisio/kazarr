import os
import sys
import tomllib
from pathlib import Path
from typing import Any

import dask
from fastapi import FastAPI, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.openapi.docs import get_swagger_ui_html
from fastapi.responses import HTMLResponse, JSONResponse
from loguru import logger as log
from starlette.middleware.gzip import GZipMiddleware

from src import exceptions
from src.api.routers import dataset, extract, isoline, mesh, probe, select

# Number of threads of the dask scheduler. Dask uses one thread per CPU by
# default, and each thread decompresses its own zarr chunks: memory grows with
# the number of CPUs of the node, while more threads barely improve throughput.
# Dask creates a pool for each thread computing a request: this is the number of
# threads per request, not per process (concurrent requests add up).
# DASK_NUM_WORKERS (read by dask itself) overrides this default.
DEFAULT_DASK_NUM_WORKERS = 2
if dask.config.get("num_workers", None) is None:
    dask.config.set(num_workers=DEFAULT_DASK_NUM_WORKERS)
log.info(
    "[KAZARR] Dask threaded scheduler with {count} threads",
    count=dask.config.get("num_workers"),
)


def _read_version() -> str:
    """Read the project version from pyproject.toml."""
    pyproject = Path(__file__).resolve().parents[2] / "pyproject.toml"
    try:
        with pyproject.open("rb") as f:
            return tomllib.load(f)["project"]["version"]
    except (OSError, KeyError, tomllib.TOMLDecodeError) as e:
        log.warning("[KAZARR] Unable to read version from {path}: {err}", path=pyproject, err=e)
        return "unknown"


APP_VERSION = _read_version()

app = FastAPI(
    title="kazarr API",
    version=APP_VERSION,
    description="A lightweight FastAPI service that exposes endpoints to interact with Zarr datasets stored in a Simple Storage Service (S3)",
    contact={
        "name": "Kalisio",
        "url": "https://kalisio.xyz",
        "email": "contact@kalisio.xyz",
    },
    docs_url=None,
)

# Compression level of the responses, from 1 (fastest) to 9 (smallest).
# Level 1 gives almost the same size as level 9 on JSON payloads, for a fraction
# of the CPU time (compression runs in the event loop and blocks it).
# 0 disables compression (e.g. when a reverse proxy already compresses responses).
GZIP_COMPRESSION_LEVEL_ENV_VAR = "GZIP_COMPRESSION_LEVEL"
DEFAULT_GZIP_COMPRESSION_LEVEL = 1


def get_gzip_compression_level():
    try:
        level = int(
            os.getenv(GZIP_COMPRESSION_LEVEL_ENV_VAR, str(DEFAULT_GZIP_COMPRESSION_LEVEL))
        )
    except ValueError:
        return DEFAULT_GZIP_COMPRESSION_LEVEL
    return min(max(level, 0), 9)


gzip_compression_level = get_gzip_compression_level()
if gzip_compression_level > 0:
    app.add_middleware(
        GZipMiddleware,
        minimum_size=1024,  # Starting from 1KB
        compresslevel=gzip_compression_level,
    )
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=False,  # Cannot be True when allow_origins is ["*"]
    allow_methods=["*"],
    allow_headers=["*"],
)


# @app.middleware("http")
# async def log_requests(request: Request, call_next):
#     start_time = time.perf_counter()
#     response = await call_next(request)
#     process_time = (time.perf_counter() - start_time) * 1000
#     try:
#         logger.info(
#             f"{request.method} {request.url.path} - {response.status_code} - {process_time:.2f}ms"
#         )
#     except Exception:
#         pass
#     return response


# Include all modular routers
app.include_router(dataset.router)
app.include_router(extract.router)
app.include_router(probe.router)
app.include_router(isoline.router)
app.include_router(select.router)
app.include_router(mesh.router)


# Global exception handlers for custom exceptions


@app.exception_handler(exceptions.GenericInternalError)
async def generic_internal_exception_handler(
    request: Request, exc: exceptions.GenericInternalError
):
    sys.stderr.write(f"[ERR {exc.error_code}]: {exc.message}\n")
    return JSONResponse(
        status_code=500, content={"detail": "An internal error occurred"}
    )


@app.exception_handler(exceptions.ConfigurationBasedException)
async def configuration_exception_handler(
    request: Request, exc: exceptions.ConfigurationBasedException
):
    return JSONResponse(status_code=500, content={"detail": exc.get()})


@app.exception_handler(exceptions.UserInputBasedException)
async def user_input_exception_handler(
    request: Request, exc: exceptions.UserInputBasedException
):
    return JSONResponse(status_code=400, content={"detail": exc.get()})


@app.exception_handler(exceptions.ResourceNotFound)
async def resource_not_found_exception_handler(
    request: Request, exc: exceptions.ResourceNotFound
):
    return JSONResponse(status_code=404, content={"detail": exc.get()})


@app.exception_handler(exceptions.RequestCancelled)
async def request_cancelled_handler(request: Request, exc: exceptions.RequestCancelled):
    log.info("[KAZARR] Request cancelled by client: {message}", message=str(exc))
    return JSONResponse(status_code=499, content={"detail": str(exc)})


# Base endpoints


@app.get(
    "/",
    summary="API Root",
    description="Provides basic information about the kazarr API.",
    operation_id="getApiInfo",
)
def read_root() -> Any:
    return {
        "name": "kazarr API",
        "version": APP_VERSION,
        "description": "A lightweight FastAPI service that exposes endpoints to interact with Zarr datasets stored in a Simple Storage Service (S3)",
        "endpoints": [
            "/health",
            "/datasets",
            "/datasets/{dataset}/metadata",
            "/datasets/{dataset}/extract",
            "/datasets/{dataset}/probe",
            "/datasets/{dataset}/isoline",
            "/datasets/{dataset}/select",
            "/datasets/{dataset}/mesh",
        ],
    }


@app.get(
    "/health",
    summary="Health Check",
    description="Check the health status of the kazarr API.",
    operation_id="healthcheck",
)
def health_check() -> Any:
    return {"status": "ok"}


@app.get("/docs", include_in_schema=False)
async def custom_swagger_ui_html(request: Request):
    token = request.query_params.get("jwt")
    openapi_url = app.openapi_url.lstrip("/")
    if token:
        openapi_url += f"?jwt={token}"

    response = get_swagger_ui_html(
        openapi_url=openapi_url,
        title=app.title + " - Swagger UI",
        swagger_ui_parameters={
            "defaultModelsExpandDepth": -1,
            "persistAuthorization": True,
        },
    )

    js_intercept_token = """
    const urlParams = new URLSearchParams(window.location.search);
    const jwt = urlParams.get('jwt');
    const path = window.location.pathname;
    const basePath = path.substring(0, path.lastIndexOf('/docs'));
    if (jwt) {
      ui.initOAuth({"persistAuthorization": true}); 
    }

    const originalFetch = window.fetch;
    window.fetch = function() {
      let url = arguments[0];
      if (typeof url === 'string') {
        if (basePath) {
          if (url.startsWith(origin) && !url.startsWith(origin + basePath)) {
            url = url.replace(origin, origin + basePath);
          }
          else if (url.startsWith('/') && !url.startsWith(basePath)) {
            url = basePath + url;
          }
        }
        if (jwt && !url.includes('jwt=')) {
          const separator = url.includes('?') ? '&' : '?';
          arguments[0] = url + separator + 'jwt=' + jwt;
        } else {
          arguments[0] = url;
        }
      }
      return originalFetch.apply(this, arguments);
    };
  """
    new_content = response.body.decode().replace(
        "</body>", f"<script>{js_intercept_token}</script></body>"
    )
    return HTMLResponse(content=new_content)
