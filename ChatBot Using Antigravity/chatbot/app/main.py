"""FastAPI entrypoint for the Lafora 3D guidance experience."""

from __future__ import annotations

from contextlib import asynccontextmanager

from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles

from chatbot.app.config import FRONTEND_DIR, settings
from hospital_api.main import init_guidance_db, router as guidance_router


@asynccontextmanager
async def lifespan(_: FastAPI):
    init_guidance_db()
    yield


def create_app() -> FastAPI:
    application = FastAPI(
        title=settings.app_name,
        version=settings.version,
        description=(
            "An interactive 3D educational guide to Lafora disease and genetic-testing "
            "program information."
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

    application.include_router(guidance_router)

    if FRONTEND_DIR.exists():
        application.mount(
            "/static",
            StaticFiles(directory=str(FRONTEND_DIR)),
            name="frontend-static",
        )

        @application.get("/", include_in_schema=False)
        def serve_hospital_site() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "hospital.html")

        @application.get("/hospital-site", include_in_schema=False)
        def serve_hospital_site_alias() -> FileResponse:
            return FileResponse(FRONTEND_DIR / "hospital.html")

    return application


app = create_app()
