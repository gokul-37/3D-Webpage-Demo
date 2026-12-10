"""FastAPI Entrypoint for MediBot Hospital Assistant + Integrated Web UI."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chatbot.app.config import FRONTEND_DIR, settings
from chatbot.app.routers.chat import router as chat_router
from chatbot.app.services.runtime import get_runtime, init_databases
from hospital_api.main import router as hospital_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_databases()
    get_runtime()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "Patient-facing Lafora disease symptom information and genetic-testing "
            "eligibility guidance assistant powered by classical NLP and hybrid retrieval."
        ),
        lifespan=lifespan,
    )

    application.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_credentials=False,
        allow_methods=["*"],
        allow_headers=["*"],
    )

    application.include_router(chat_router)
    application.include_router(hospital_router)

    @application.api_route("/health", methods=["GET", "HEAD"], tags=["system"])
    def health_check() -> dict[str, str]:
        return {
            "status": "ok",
            "service": "medibot-chatbot",
            "version": settings.version,
        }

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="frontend-static",
        )

        @application.get("/", include_in_schema=False)
        def serve_chat_ui() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "index.html")

        @application.get("/hospital-site", include_in_schema=False)
        def serve_hospital_site() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "hospital.html")

    return application


app = create_app()
