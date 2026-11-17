"""The API is a thin layer over predict_polar: these tests say the layer adds nothing.

Data-free. The fixture builds its own two-member model in a temp folder (one
hidden layer of 8, never trained: the numbers mean nothing, the plumbing is what
is tested). FastAPI's TestClient drives the app in-process, so no server, no
port, and the `with` block runs the lifespan, which is where the model loads.
"""

from __future__ import annotations

import json

import numpy as np
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from airfoil_surrogate.api import RateLimiter, create_app
from airfoil_surrogate.bundle import Standardizer, build_mlp, save_bundle
from airfoil_surrogate.features import ALPHA_RANGE, DEFAULT_ALPHAS, FEATURES, RE_RANGE, TARGETS
from airfoil_surrogate.surrogate import Surrogate, predict_polar

POLAR_COLS = ["alpha", "cl", "cd", "cm", "log10_cd",
              "cl_spread", "log10_cd_spread", "cm_spread", "out_of_range"]


def naca0012(n: int = 101) -> np.ndarray:
    """The analytic section, open TE (the -0.1015 form), cosine-spaced, Selig order."""
    x = 0.5 * (1 - np.cos(np.linspace(0, np.pi, n)))
    yt = 5 * 0.12 * (0.2969 * np.sqrt(x) - 0.1260 * x - 0.3516 * x**2
                     + 0.2843 * x**3 - 0.1015 * x**4)
    upper = np.column_stack([x[::-1], yt[::-1]])     # TE -> LE along the upper surface
    lower = np.column_stack([x[1:], -yt[1:]])        # LE -> TE along the lower surface
    return np.vstack([upper, lower])


@pytest.fixture(scope="module")
def model_dir(tmp_path_factory):
    """fold0.pt and fold1.pt: two members that agree on everything Surrogate.load checks."""
    rng = np.random.default_rng(0)
    n = 64
    train = pd.DataFrame(rng.normal(size=(n, len(FEATURES))), columns=FEATURES)
    train["log10_re"] = rng.uniform(5, 7, n)
    train["alpha"] = rng.uniform(*ALPHA_RANGE, n)
    for t, (lo, hi) in zip(TARGETS, [(-0.5, 1.5), (-2.5, -1.0), (-0.2, 0.05)]):
        train[t] = rng.uniform(lo, hi, n)
    d = tmp_path_factory.mktemp("tiny_model")
    for k in range(2):
        torch.manual_seed(k)
        save_bundle(d / f"fold{k}.pt", build_mlp([8]), Standardizer().fit(train),
                    {"hidden": [8]}, train, data_version="test", commit="0000000")
    return d


@pytest.fixture(scope="module")
def client(model_dir):
    with TestClient(create_app(model_dir)) as c:     # `with` runs the lifespan: the model loads here
        yield c


@pytest.fixture(scope="module")
def body():
    return {"coordinates": naca0012().tolist(), "re": 1e6,
            "alphas": list(DEFAULT_ALPHAS), "name": "n0012"}


def test_health_reports_the_loaded_model(client):
    r = client.get("/health")
    assert r.status_code == 200
    h = r.json()
    assert h["status"] == "ok"
    assert h["n_members"] == 2 and h["data_version"] == "test" and h["commit"] == "0000000"
    assert h["device"] == "cpu" and h["torch_threads"] >= 1


def test_polar_has_the_shape_the_package_gives(client, body):
    r = client.post("/polar", json=body)
    assert r.status_code == 200, r.text
    out = r.json()
    assert len(out["polar"]) == 41
    assert list(out["polar"][0]) == POLAR_COLS
    df = pd.DataFrame(out["polar"])
    assert df["alpha"].tolist() == list(DEFAULT_ALPHAS)
    # predict_polar computes cd = 10 ** log10_cd in float32, the networks' output
    # dtype; recomputed here in float64 they agree to float32 precision (~1e-7).
    np.testing.assert_allclose(df["cd"], 10 ** df["log10_cd"], rtol=1e-6)
    assert (df[["cl_spread", "log10_cd_spread", "cm_spread"]] >= 0).all().all()
    assert df["out_of_range"].dtype == bool
    d = out["diagnostics"]
    assert d["n_members"] == 2 and d["data_version"] == "test" and d["commit"] == "0000000"
    assert abs(d["norm_rotation_deg"]) < 1e-6          # the analytic section is chord-aligned already
    assert d["te_thickness_pinned"] is False           # open TE: the fit keeps a positive gap
    assert d["weights_flag"] is False and d["max_abs_weight"] < 2


def test_api_equals_predict_polar_exactly(client, body, model_dir):
    """The networks return float32; the JSON carries each value widened to float64,
    which is exact, and floats round-trip through JSON by repr, also exact. So after
    the same widening, the API's numbers ARE predict_polar's: no tolerance."""
    r = client.post("/polar", json=body)
    api = pd.DataFrame(r.json()["polar"])[POLAR_COLS]
    direct, diag = predict_polar(Surrogate.load(model_dir), naca0012(), 1e6, DEFAULT_ALPHAS, name="n0012")
    direct = direct[POLAR_COLS].reset_index(drop=True)
    direct = direct.astype({c: "float64" for c in POLAR_COLS if c != "out_of_range"})
    pd.testing.assert_frame_equal(api, direct, check_exact=True)
    assert r.json()["diagnostics"] == diag


def test_alphas_default_to_the_training_grid(client, body):
    r = client.post("/polar", json={k: v for k, v in body.items() if k != "alphas"})
    assert r.status_code == 200, r.text
    assert [row["alpha"] for row in r.json()["polar"]] == list(DEFAULT_ALPHAS)


@pytest.mark.parametrize("field, value, mention, rng", [
    ("alphas", [0.0, 15.5], "15.5", ALPHA_RANGE),
    ("alphas", [-5.5], "-5.5", ALPHA_RANGE),
    ("re", 5e4, "Re", RE_RANGE),
    ("re", 2e7, "Re", RE_RANGE),
])
def test_outside_the_grid_is_a_422_from_the_package(client, body, field, value, mention, rng):
    """The refusal is predict_polar's (decision 4); the API only changes its status code."""
    r = client.post("/polar", json={**body, field: value})
    assert r.status_code == 422, r.text
    assert mention in r.json()["detail"] and str(rng) in r.json()["detail"]


@pytest.mark.parametrize("bad", [
    {"coordinates": [[1.0, 0.0], [0.5, 0.1], [0.0, 0.0]]},     # three points
    {"coordinates": [[1.0, 0.0, 0.0]] * 5},                    # triples, not pairs
    {"coordinates": "n0012.dat"},                              # a path is not coordinates
    {"re": "a million"},
])
def test_a_malformed_body_is_a_422_from_pydantic(client, body, bad):
    r = client.post("/polar", json={**body, **bad})
    assert r.status_code == 422, r.text
    assert "detail" in r.json()


def test_nan_alpha_is_a_422_from_the_package(client, body):
    """httpx refuses to send NaN as JSON (it isn't JSON), so the body goes as raw text,
    the way a hand-written client could send it. predict_polar's finite check catches it."""
    raw = json.dumps({**body, "alphas": [0.0, float("nan")]}, allow_nan=True)
    r = client.post("/polar", content=raw, headers={"content-type": "application/json"})
    assert r.status_code == 422, r.text
    assert "nan" in r.json()["detail"]


@pytest.mark.filterwarnings("ignore::RuntimeWarning")   # aerosandbox divides by the zero chord, on purpose here
def test_degenerate_coordinates_are_a_422_not_a_500(client, body):
    """Ten copies of one point: no chord, so the normalisation and the fit cannot
    produce numbers. Whatever aerosandbox does with it, the caller gets a 422 that
    says so, never a 500 with the traceback in the server log."""
    r = client.post("/polar", json={**body, "coordinates": [[0.0, 0.0]] * 10})
    assert r.status_code == 422, r.text


def test_openapi_lists_both_routes(client):
    paths = client.get("/openapi.json").json()["paths"]
    assert {"/health", "/polar"} <= set(paths)


def test_a_missing_model_folder_fails_at_startup(tmp_path):
    """Surrogate.load refuses an empty folder, so the app never starts: better than
    a server that answers /health and fails on the first /polar."""
    with pytest.raises(ValueError), TestClient(create_app(tmp_path)):
        pass

# --- the rate limit (M5 week 4) -------------------------------------------------

class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_rate_limiter_is_off_at_zero():
    rl = RateLimiter(0)
    assert all(rl.wait("a") == 0.0 for _ in range(1000)) and not rl.calls


def test_rate_limiter_is_per_client_and_its_window_slides():
    clock = FakeClock()
    rl = RateLimiter(3, window=60.0, clock=clock)
    assert [rl.wait("a") for _ in range(3)] == [0.0, 0.0, 0.0]
    assert rl.wait("a") == 60.0                  # the fourth call waits for the first to age out
    assert rl.wait("b") == 0.0                   # another client is not affected
    clock.t += 59.0
    assert rl.wait("a") == 1.0
    clock.t += 1.0
    assert rl.wait("a") == 0.0                   # the first call has left the window


def test_a_refused_call_is_not_counted():
    clock = FakeClock()
    rl = RateLimiter(1, window=10.0, clock=clock)
    assert rl.wait("a") == 0.0
    assert all(rl.wait("a") > 0 for _ in range(50))
    clock.t += 10.0
    assert rl.wait("a") == 0.0                   # hammering did not extend the wait


def test_polar_is_limited_and_health_never_is(model_dir, body):
    with TestClient(create_app(model_dir, rate_limit=3)) as c:
        assert c.get("/health").json()["rate_limit"] == 3
        codes = [c.post("/polar", json=body).status_code for _ in range(5)]
        assert codes == [200, 200, 200, 429, 429]
        r = c.post("/polar", json=body)
        assert r.status_code == 429 and 1 <= int(r.headers["retry-after"]) <= 60
        assert "3 polars a minute" in r.json()["detail"]
        assert all(c.get("/health").status_code == 200 for _ in range(20))


def test_the_limit_follows_the_last_forwarded_address(model_dir, body):
    """Cloud Run appends the caller's address to X-Forwarded-For, so entries a caller
    puts in front of it change nothing; a different last entry is a different caller."""
    with TestClient(create_app(model_dir, rate_limit=2)) as c:
        def call(xff):
            return c.post("/polar", json=body, headers={"x-forwarded-for": xff}).status_code
        assert [call("203.0.113.7"), call("203.0.113.7"), call("203.0.113.7")] == [200, 200, 429]
        assert call("1.2.3.4, 203.0.113.7") == 429
        assert call("9.9.9.9,203.0.113.7") == 429
        assert call("203.0.113.8") == 200


def test_no_limit_unless_asked(client, body):
    """The default app, as every other test here uses it: AIRFOIL_RATE_LIMIT unset, no limit."""
    assert client.get("/health").json()["rate_limit"] == 0
    assert {client.post("/polar", json=body).status_code for _ in range(70)} == {200}
