"""Tiny web server: serves the call page and hands out LiveKit access tokens.

  python server.py               -> web page only (agent runs separately)
  python server.py --with-agent  -> web page + starts the voice agent (used on Hugging Face)
"""

import os
import pathlib
import secrets
import subprocess
import sys

from aiohttp import web
from dotenv import load_dotenv
from livekit import api

load_dotenv(".env")
HERE = pathlib.Path(__file__).parent
env = lambda k: os.environ.get(k, "").strip()  # noqa: E731


async def index(_: web.Request) -> web.FileResponse:
    return web.FileResponse(HERE / "web" / "index.html")


async def token(_: web.Request) -> web.Response:
    room = f"vijay-{secrets.token_hex(4)}"
    identity = f"visitor-{secrets.token_hex(3)}"
    jwt = (
        api.AccessToken(env("LIVEKIT_API_KEY"), env("LIVEKIT_API_SECRET"))
        .with_identity(identity)
        .with_name("Customer")
        .with_ttl(__import__("datetime").timedelta(minutes=15))
        .with_grants(api.VideoGrants(room_join=True, room=room))
        .to_jwt()
    )
    return web.json_response({"url": env("LIVEKIT_URL"), "token": jwt})


async def health(_: web.Request) -> web.Response:
    return web.Response(text="ok")


def main() -> None:
    if "--with-agent" in sys.argv:
        # The voice agent runs as its own process next to the web server.
        subprocess.Popen([sys.executable, str(HERE / "agent.py"), "start"], cwd=HERE)
    app = web.Application()
    app.add_routes([web.get("/", index), web.get("/api/token", token), web.get("/healthz", health)])
    web.run_app(app, host="0.0.0.0", port=int(os.environ.get("PORT", "7860")))


if __name__ == "__main__":
    main()
