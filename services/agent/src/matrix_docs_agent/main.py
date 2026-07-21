"""Agent service entrypoint (FastAPI app / ASGI)."""

from collections.abc import AsyncIterator
from contextlib import AsyncExitStack, asynccontextmanager
from pathlib import Path

import structlog
from fastapi import FastAPI, Request
from fastapi.responses import JSONResponse
from langchain_core.language_models import BaseChatModel
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.checkpoint.sqlite.aio import AsyncSqliteSaver

from matrix_agent_api import ErrorInfo, ErrorResponse
from matrix_docs_agent.agent.graph import build_graph
from matrix_docs_agent.api.routes import router
from matrix_docs_agent.application.chat_service import ChatService, UpstreamLLMError
from matrix_docs_agent.config import AgentSettings
from matrix_docs_agent.infrastructure.llm import build_chat_model
from matrix_docs_agent.infrastructure.logging import configure_logging

log = structlog.get_logger(__name__)


def _error_response(status_code: int, error: ErrorInfo) -> JSONResponse:
    return JSONResponse(status_code=status_code, content=ErrorResponse(error=error).model_dump())


async def _upstream_error_handler(request: Request, exc: Exception) -> JSONResponse:
    return _error_response(502, ErrorInfo(code="upstream_error", message="LLM backend unavailable"))


async def _internal_error_handler(request: Request, exc: Exception) -> JSONResponse:
    log.exception("unhandled_error", path=request.url.path)
    return _error_response(500, ErrorInfo(code="internal_error", message="internal server error"))


async def _open_sqlite_saver(settings: AgentSettings, stack: AsyncExitStack) -> AsyncSqliteSaver:
    """Open (and create tables for) the SQLite-backed checkpointer."""
    Path(settings.checkpoint_db_path).parent.mkdir(parents=True, exist_ok=True)
    saver = await stack.enter_async_context(
        AsyncSqliteSaver.from_conn_string(settings.checkpoint_db_path)
    )
    await saver.setup()
    return saver


def create_app(
    settings: AgentSettings | None = None,
    chat_model: BaseChatModel | None = None,
    checkpointer: BaseCheckpointSaver | None = None,
) -> FastAPI:
    """App factory; tests inject settings, a fake chat model, and a checkpointer.

    In production the checkpointer is a SQLite saver opened for the app's
    lifetime; tests pass an in-memory `MemorySaver` to avoid touching disk.
    """
    app_settings = settings or AgentSettings()
    configure_logging(app_settings.log_level, app_settings.log_format)

    @asynccontextmanager
    async def lifespan(app: FastAPI) -> AsyncIterator[None]:
        # Built once per process; ChatOllama construction does no I/O.
        model = chat_model or build_chat_model(app_settings)
        async with AsyncExitStack() as stack:
            saver = checkpointer or await _open_sqlite_saver(app_settings, stack)
            app.state.settings = app_settings
            app.state.chat_service = ChatService(build_graph(model, saver))
            log.info(
                "agent_started",
                generation_model=app_settings.generation_model,
                ollama_base_url=app_settings.ollama_base_url,
            )
            yield

    app = FastAPI(title="Matrix Docs Agent", lifespan=lifespan)
    app.include_router(router)
    app.add_exception_handler(UpstreamLLMError, _upstream_error_handler)
    app.add_exception_handler(Exception, _internal_error_handler)
    return app


app = create_app()
