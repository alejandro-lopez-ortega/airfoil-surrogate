"""The API: POST /polar and GET /health, a thin layer over predict_polar.

The package already refuses alpha and Re outside the training grid and never
refuses geometry (M5 week 1, decision 4); the API adds nothing to those rules.
It turns the request body into the arguments predict_polar takes, and turns the
package's refusal into a 422 carrying the same message. The served model is
always the mean of the members (decision 1): there is no `members` field.

    uv run uvicorn airfoil_surrogate.api:app                  # from the repo root
    AIRFOIL_MODEL_DIR=/some/fold_dir uv run uvicorn ...       # another model folder

The model folder is read from AIRFOIL_MODEL_DIR (default models/mlp_tuned_v2,
relative to the working directory) when the app STARTS, not when the module is
imported, so importing this module never touches the disk.
"""

from __future__ import annotations

import os
from contextlib import asynccontextmanager
from importlib.metadata import PackageNotFoundError, version

import numpy as np
import torch
from fastapi import FastAPI, HTTPException, Request
from pydantic import BaseModel, Field

from airfoil_surrogate.features import (
    ALPHA_RANGE,
    RE_RANGE,
    TARGETS,
    OutsideTrainingGrid,
)
from airfoil_surrogate.surrogate import Surrogate, predict_polar

DEFAULT_MODEL_DIR = "models/mlp_tuned_v2"
DEFAULT_ALPHAS = np.arange(-5.0, 15.01, 0.5)      # the training grid: 41 values, exact halves

try:
    __version__ = version("airfoil-surrogate")
except PackageNotFoundError:                     # a checkout that isn't installed
    __version__ = "0+unknown"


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


# --- the app -----------------------------------------------------------------

def create_app(model_dir: str | os.PathLike | None = None) -> FastAPI:
    """Build the app around one model folder. The tests call this with a tiny
    folder; uvicorn uses the module-level `app`, which reads AIRFOIL_MODEL_DIR."""
    model_dir = model_dir or os.environ.get("AIRFOIL_MODEL_DIR", DEFAULT_MODEL_DIR)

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
        )

    # A plain `def`, not `async def`: FastAPI then runs it in a worker thread, so
    # the milliseconds torch spends never block the event loop that is answering
    # /health and everything else.
    @app.post("/polar", response_model=PolarResponse)
    def polar(req: PolarRequest, request: Request) -> PolarResponse:
        s: Surrogate = request.app.state.surrogate
        alphas = DEFAULT_ALPHAS if req.alphas is None else np.asarray(req.alphas, dtype=np.float64)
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
