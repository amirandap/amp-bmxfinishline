"""Frontend router – serves the Vite-built SPA, or a hint when it isn't built."""

from __future__ import annotations

from fastapi import APIRouter
from fastapi.responses import HTMLResponse, FileResponse

from app.api.common import PROJECT_ROOT

router = APIRouter(include_in_schema=False)

# Vite's output; main.py mounts the same folder at /static
FRONTEND_DIST = PROJECT_ROOT / "app" / "frontend" / "dist"


@router.get("/", response_class=HTMLResponse)
def index():
    """Serve the built Vite SPA.  If not yet built, show a quick-start hint."""
    built_index = FRONTEND_DIST / "index.html"
    if built_index.is_file():
        # Asset names change with every build; a cached index would ask for old ones
        return FileResponse(built_index, media_type="text/html", headers={"Cache-Control": "no-cache"})
    return HTMLResponse(
        "<!doctype html><html lang='en'><meta charset='utf-8'><title>Finishline</title>"
        "<h2>The web interface isn't built yet</h2>"
        "<p>Run <code>cd app/frontend &amp;&amp; npm install &amp;&amp; npm run build</code>, then reload this page.</p>"
        "<p>While developing, run <code>npm run dev</code> there and open "
        "<a href='http://localhost:5173'>localhost:5173</a>.</p>"
        "<p>The API is running: see <a href='/docs'>/docs</a>.</p></html>"
    )
