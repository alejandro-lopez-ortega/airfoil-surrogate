"""The API: POST /polar and GET /health, a thin layer over predict_polar.

The package already refuses alpha and Re outside the training grid and never
refuses geometry (M5 week 1, decision 4); the API adds nothing to those rules.
It turns the request body into the arguments predict_polar takes, and turns the
package's refusal into a 422 carrying the same message. The served model is
always the mean of the members (decision 1): there is no `members` field.

    uv run uvicorn airfoil_surrogate.api:app                  # from the repo root
    AIRFOIL_MODEL_DIR=/some/fold_dir uv run uvicorn ...       # another model folder
    AIRFOIL_RATE_LIMIT=60 uv run uvicorn ...                  # at most 60 polars a minute per address

The model folder is read from AIRFOIL_MODEL_DIR (default models/mlp_tuned_v2,
relative to the working directory) when the app STARTS, not when the module is
imported, so importing this module never touches the disk.
"""

from __future__ import annotations

import math
import os
import threading
import time
from collections import defaultdict, deque
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from fastapi import Depends, FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from airfoil_surrogate.features import (
    ALPHA_RANGE,
    DEFAULT_ALPHAS,
    RE_RANGE,
    TARGETS,
    OutsideTrainingGrid,
)
from airfoil_surrogate.surrogate import Surrogate, predict_polar

DEFAULT_MODEL_DIR = "models/mlp_tuned_v2"

try:
    __version__ = version("airfoil-surrogate")
except PackageNotFoundError:                     # a checkout that isn't installed
    __version__ = "0+unknown"

class RateLimiter:
    """At most `limit` calls per `window` seconds from one client; limit 0 switches it off.

    A sliding window: each client's recent call times are kept, and the ones older
    than the window dropped. It lives in this process's memory, which is enough for
    one instance (the deployment runs with --max-instances 1)."""

    def __init__(self, limit: int, window: float = 60.0, clock=time.monotonic):
        self.limit, self.window, self.clock = int(limit), float(window), clock
        self.calls: dict[str, deque[float]] = defaultdict(deque)
        self.lock = threading.Lock()              # /polar runs in worker threads

    def wait(self, key: str) -> float:
        """0.0, and the call is counted; or the seconds until this client may call again."""
        if self.limit <= 0:
            return 0.0
        now = self.clock()
        with self.lock:
            if len(self.calls) > 10_000:          # never grow without bound
                self.calls.clear()
            q = self.calls[key]
            while q and now - q[0] >= self.window:
                q.popleft()
            if len(q) >= self.limit:
                return self.window - (now - q[0])
            q.append(now)
            return 0.0


def client_key(request: Request) -> str:
    """Who is calling. Behind Cloud Run the socket's peer is Google's proxy, which
    appends the address it saw to X-Forwarded-For: the LAST entry is the one a
    caller cannot forge. With no proxy in front, the header is the caller's own and
    the limit is only as honest as they are."""
    xff = request.headers.get("x-forwarded-for")
    if xff:
        return xff.rsplit(",", 1)[-1].strip()
    return request.client.host if request.client else "unknown"


# --- what comes in, what goes out ------------------------------------------
# A request body is a pydantic class; so is the response. pydantic checks the
# SHAPE of the request (a list of (x, y) pairs, floats, at least four points);
# predict_polar checks the RANGES, so that rule stays in one place.

class PolarRequest(BaseModel):
    coordinates: list[tuple[float, float]] = Field(
        min_length=4,
        description="(x, y) pairs in Selig order: TE -> upper surface -> LE -> lower surface -> TE. "
                    "Any scale, position or rotation: the section is normalised, and "
                    "diagnostics.norm_rotation_deg reports the rotation applied.",
    )
    re: float = Field(description=f"Reynolds number, {RE_RANGE[0]:g} to {RE_RANGE[1]:g}")
    alphas: list[float] | None = Field(
        default=None,
        description=f"Angles of attack in degrees from the chord line, {ALPHA_RANGE[0]:g} to "
                    f"{ALPHA_RANGE[1]:g}. Default: -5 to 15 in steps of 0.5, the training grid.",
    )
    name: str = Field(default="af", max_length=64, description="A label for the section; cosmetic.")


class PolarRow(BaseModel):
    alpha: float
    cl: float
    cd: float
    cm: float
    log10_cd: float
    cl_spread: float
    log10_cd_spread: float
    cm_spread: float
    out_of_range: bool


class Diagnostics(BaseModel):
    norm_rotation_deg: float
    fit_max_dy: float
    te_thickness_pinned: bool
    max_abs_weight: float
    weights_flag: bool
    n_members: int
    data_version: str
    commit: str


class PolarResponse(BaseModel):
    polar: list[PolarRow]
    diagnostics: Diagnostics


class Health(BaseModel):
    status: str
    version: str
    n_members: int
    data_version: str
    commit: str
    device: str
    torch_threads: int
    rate_limit: int


# --- the app -----------------------------------------------------------------

def create_app(model_dir: str | os.PathLike | None = None, rate_limit: int | None = None) -> FastAPI:
    """Build the app around one model folder. The tests call this with a tiny
    folder; uvicorn uses the module-level `app`, which reads AIRFOIL_MODEL_DIR."""
    model_dir = model_dir or os.environ.get("AIRFOIL_MODEL_DIR", DEFAULT_MODEL_DIR)
    if rate_limit is None:
        rate_limit = int(os.environ.get("AIRFOIL_RATE_LIMIT", "0"))
    limiter = RateLimiter(rate_limit)

    def throttle(request: Request) -> None:
        """A dependency of /polar only: /health, /docs and the page are never limited."""
        wait = limiter.wait(client_key(request))
        if wait > 0:
            seconds = math.ceil(wait)
            raise HTTPException(
                status_code=429, headers={"Retry-After": str(seconds)},
                detail=f"more than {limiter.limit} polars a minute from this address; "
                       f"try again in {seconds} s")
        
    @asynccontextmanager
    async def lifespan(app: FastAPI):
        # Runs once, before the first request, and raises if the folder is wrong,
        # so a broken deployment fails at start-up rather than on the first call.
        # CPU (decision 5): the container has no GPU, and the same input gives
        # the same answer on any machine.
        app.state.surrogate = Surrogate.load(model_dir, device="cpu")
        yield
        # Nothing to release: the networks go away with the process.

    app = FastAPI(
        title="airfoil-surrogate",
        version=__version__,
        description="A fast surrogate for XFOIL: coordinates in, a polar out.",
        lifespan=lifespan,
    )

    @app.get("/health", response_model=Health)
    def health(request: Request) -> Health:
        s: Surrogate = request.app.state.surrogate
        return Health(
            status="ok",
            version=__version__,
            n_members=s.n_members,
            data_version=s.data_version,
            commit=s.commit,
            device=str(s.device),
            torch_threads=torch.get_num_threads(),
            rate_limit=limiter.limit,
        )

    # A plain `def`, not `async def`: FastAPI then runs it in a worker thread, so
    # the milliseconds torch spends never block the event loop that is answering
    # /health and everything else.
    @app.post("/polar", response_model=PolarResponse, dependencies=[Depends(throttle)])
    def polar(req: PolarRequest, request: Request) -> PolarResponse:
        s: Surrogate = request.app.state.surrogate
        alphas = np.asarray(DEFAULT_ALPHAS) if req.alphas is None else np.asarray(req.alphas, dtype=np.float64)
        coords = np.asarray(req.coordinates, dtype=np.float64)
        try:
            polar, diag = predict_polar(s, coords, req.re, alphas, name=req.name)
        except OutsideTrainingGrid as e:            # the package's refusal, same words, as a 422
            raise HTTPException(status_code=422, detail=str(e)) from e
        except (ValueError, FloatingPointError, np.linalg.LinAlgError) as e:
            raise HTTPException(status_code=422, detail=f"the coordinates could not be fitted: {e}") from e
        if not np.isfinite(polar[TARGETS].to_numpy()).all():
            raise HTTPException(status_code=422, detail="the fit of these coordinates gives non-finite "
                                "values: is this a closed section in Selig order, with a non-zero chord?")
        # DataFrame -> a list of dicts with plain Python floats and bools; the
        # response model validates every row. The diagnostics dict already matches.
        return PolarResponse(polar=polar.to_dict("records"), diagnostics=diag)

    return app


app = create_app()
