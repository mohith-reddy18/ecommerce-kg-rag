"""Launch the FastAPI backend server with Uvicorn."""

import os

import uvicorn


def main() -> None:
    host = os.environ.get("API_HOST", "127.0.0.1")
    port = int(os.environ.get("API_PORT", "8000"))
    reload_enabled = os.environ.get("API_RELOAD", "true").strip().lower() in ("1", "true", "yes")
    uvicorn.run("api.app:app", host=host, port=port, reload=reload_enabled)


if __name__ == "__main__":
    main()

