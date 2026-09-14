# M0 — Environment Setup Checklist
**Window:** Tue 11 Aug → Fri 21 Aug 2026
**Goal:** A working toolchain. No project code this week.
**Format:** ACTION → EXPECTED RESULT. Do not proceed past a failed gate.

---

## How to use this

Each session is sized to its block. Sessions A–C are one hour each and are **independent** — if one runs long, stop at the gate and pick up next evening. Session D needs a contiguous block.

**Rule for every session:** the last 5 minutes go in `NOTES.md`. Write what you did, what broke, and *the single next action*. This is your logbook. It's what makes a 1-hour Tuesday block productive instead of 40 minutes of "where was I."

---

## SESSION A — WSL2 install
**Tue 11 Aug · ~45 min · mostly waiting**

- [x] **A1.** Open PowerShell **as Administrator**
  `Win` → type `powershell` → `Ctrl+Shift+Enter`
  → **EXPECT:** title bar reads "Administrator: Windows PowerShell"

- [x] **A2.** Install WSL
  ```powershell
  wsl --install
  ```
  → **EXPECT:** downloads WSL + Ubuntu, tells you to reboot

  > **If it fails with a virtualization error:** SVM Mode / AMD-V is off in BIOS. Reboot into BIOS, enable it, retry. Unlikely on a gaming build, but it's the one hardware prerequisite.

- [x] **A3.** Reboot

- [x] **A4.** Ubuntu launches automatically post-reboot and prompts for a UNIX username and password
  → **EXPECT:** a `$` prompt when done
  > This account is **unrelated** to your Windows login. The password **will not echo** as you type — no asterisks, nothing. That is normal, not a broken keyboard. Pick something you'll actually remember; you'll type it for every `sudo`.

- [x] **A5. GATE — verify WSL version.** Back in PowerShell:
  ```powershell
  wsl -l -v
  ```
  → **EXPECT:** `Ubuntu`, `Running`, **`VERSION 2`**
  → **STOP if VERSION is 1.** Fix: `wsl --set-version Ubuntu 2`

- [x] **A6. GATE — verify GPU passthrough.** In the **Ubuntu** terminal:
  ```bash
  nvidia-smi
  ```
  → **EXPECT:** a table showing your RTX 5090
  > ⚠️ **Do NOT install an NVIDIA driver inside Ubuntu.** WSL2 uses your existing Windows driver through a passthrough layer. Installing a Linux driver in WSL is the single most common way people break CUDA here, and it's hard to undo. If `nvidia-smi` works, you are done — there is nothing else to install.

- [x] **A7.** Optional but worth it: install **Windows Terminal** from the Microsoft Store if you don't have it. Tabs, sane copy/paste, much better than the default console.

- [x] **A8.** Write `NOTES.md` entry.

---

## SESSION B — Base system, Python, uv
**Wed 12 Aug · ~1 h**

All commands in the **Ubuntu** terminal.

- [x] **B1.** Update the package index and upgrade
  ```bash
  sudo apt update && sudo apt upgrade -y
  ```
  → **EXPECT:** completes without error. First run may take several minutes.

- [x] **B2.** Install build tooling
  ```bash
  sudo apt install -y build-essential gfortran git curl unzip
  ```
  → **EXPECT:** clean install
  > `gfortran` isn't needed for XFOIL anymore (it's packaged), but you'll want it eventually and it's 30 seconds now.

- [x] **B3.** Confirm Python
  ```bash
  python3 --version
  ```
  → **EXPECT:** `Python 3.12.x` (ships with Ubuntu 24.04)

- [x] **B4.** Configure git identity
  ```bash
  git config --global user.name "Your Name"
  git config --global user.email "you@example.com"
  ```

- [x] **B5.** Install `uv`
  ```bash
  curl -LsSf https://astral.sh/uv/install.sh | sh
  ```
  Then **close and reopen the terminal** (or `source $HOME/.local/bin/env`).

- [x] **B6. GATE**
  ```bash
  uv --version
  ```
  → **EXPECT:** a version string
  > **What `uv` is, in one line:** a fast replacement for `pip` + `venv` + `conda`. It creates isolated per-project environments and resolves dependencies deterministically. You'll use `uv add <pkg>` instead of `pip install`, and it records what you installed so the environment is reproducible — which is exactly what M4 is about.

- [x] **B7.** Write `NOTES.md` entry.

---

## SESSION C — XFOIL
**Thu 13 Aug · ~1 h**

- [x] **C1.** Install
  ```bash
  sudo apt install -y xfoil
  ```
  → **EXPECT:** installs cleanly
  > If it reports the package can't be found: `sudo add-apt-repository universe && sudo apt update`, then retry.

- [x] **C2.** Launch
  ```bash
  xfoil
  ```
  → **EXPECT:** ASCII banner and an `XFOIL   c>` prompt

- [x] **C3. Turn off graphics.** At the `XFOIL c>` prompt:
  ```
  PLOP
  G
  
  ```
  (type `PLOP`, then `G` to toggle graphics off, then blank line to return)
  > **Why this matters more than it looks:** XFOIL wants to open an X11 plot window. Under WSLg that mostly works, but in the batch driver you'll write at M1 — 24 parallel instances — plot windows are a disaster. Learn this toggle now; it goes in the driver's very first commands.

- [x] **C4. Smoke test.** Still at the `XFOIL c>` prompt, type these in order:
  ```
  NACA 0012
  OPER
  VISC 1e6
  ALFA 5
  ```
  → **EXPECT:** an iteration trace, then converged values printed. **Cl should land near 0.55, Cd near 0.008.**
  > Thin-airfoil theory says `Cl = 2π·α = 2π(5π/180) ≈ 0.548`. Viscous effects pull it slightly below inviscid. **You already know whether this number is right** — that instinct is the reason this project is a good fit for you, and it's the check that will catch a broken pipeline at M2 when someone without your background would ship garbage.

- [x] **C5.** Exit: blank line to leave OPER, then `QUIT`

- [x] **C6. GATE — non-interactive test.** This is the mode your driver will actually use:
  ```bash
  printf 'PLOP\nG\n\nNACA 0012\nOPER\nVISC 1e6\nALFA 5\n\nQUIT\n' | xfoil
  ```
  → **EXPECT:** same numbers as C4, no window, returns to shell prompt
  → **STOP if this hangs.** `Ctrl+C` out. Piping stdin is the entire foundation of M1; if it doesn't work, nothing downstream does.

- [x] **C7.** Write `NOTES.md` entry.

---

## SESSION D — PyTorch, NeuralFoil, repo
**Weekend 15–16 Aug · 2–3 h contiguous**

### D-1: Repository skeleton

- [x] **D1.** Create the project
  ```bash
  cd ~
  uv init airfoil-surrogate
  cd airfoil-surrogate
  ```
  → **EXPECT:** `pyproject.toml`, `.git/`, a starter `main.py`

- [x] **D2.** Build the directory structure **by hand** (learn the layout, don't paste blindly):
  ```bash
  mkdir -p data/raw data/processed src/airfoil_surrogate scripts tests notebooks
  touch src/airfoil_surrogate/__init__.py NOTES.md
  ```

  | Path | Purpose |
  |---|---|
  | `data/raw/` | UIUC `.dat` files, never edited |
  | `data/processed/` | Generated Parquet — regenerable, so gitignored |
  | `src/airfoil_surrogate/` | Importable package: geometry, xfoil driver, training |
  | `scripts/` | Entry points you run from the shell |
  | `tests/` | pytest, starting at M4 |
  | `notebooks/` | Exploration only — nothing load-bearing lives here |

- [x] **D3.** Write `.gitignore`:
  ```
  data/raw/
  data/processed/
  .venv/
  __pycache__/
  *.pyc
  .ipynb_checkpoints/
  mlruns/
  ```

### D-2: PyTorch + GPU

- [x] **D4.** Go to **https://pytorch.org/get-started/locally/** and select Linux / pip / CUDA. Use the command it gives you.
  > Get it from the site rather than from me — the current CUDA build tag moves, and your 5090 (Blackwell) needs a recent one. A stale copy-paste is how you end up on a CPU-only wheel.

  Adapt it to `uv` — e.g.:
  ```bash
  uv add torch --index https://download.pytorch.org/whl/cu128
  ```

- [x] **D5. GATE — prove the GPU is real.** Create `scripts/check_gpu.py`:
  ```python
  import time
  import torch

  print("torch:", torch.__version__, "| cuda:", torch.version.cuda)
  print("available:", torch.cuda.is_available())
  print("device:", torch.cuda.get_device_name(0))
  print("capability:", torch.cuda.get_device_capability(0))

  torch.set_float32_matmul_precision("high")
  x = torch.randn(8192, 8192, device="cuda")
  for _ in range(3):
      x @ x
  torch.cuda.synchronize()

  t = time.perf_counter()
  for _ in range(20):
      x @ x
  torch.cuda.synchronize()
  dt = time.perf_counter() - t

  print(f"{20 * 2 * 8192**3 / dt / 1e12:.1f} TFLOP/s")
  ```
  ```bash
  uv run scripts/check_gpu.py
  ```
  → **EXPECT:** `available: True`, device names the 5090, **capability `(12, 0)`** (Blackwell = sm_120), and a throughput figure in the **hundreds** of TFLOP/s.
  → **STOP if throughput is single or low double digits.** That means it's silently on CPU, or JIT-compiling from PTX because the wheel predates Blackwell. `is_available: True` alone does **not** prove the GPU is being used properly — this is exactly the failure mode the plan flagged, and it's why the benchmark is here instead of a one-line check.

### D-3: NeuralFoil (your benchmark)

- [x] **D6.** Install
  ```bash
  uv add neuralfoil aerosandbox
  ```

- [ ] **D7.** Reproduce a polar. Check the current API at **https://github.com/peterdsharpe/NeuralFoil** — I'd rather you read the README than trust my recollection of the exact signature. Roughly:
  ```python
  import aerosandbox as asb
  import neuralfoil as nf

  af = asb.Airfoil("naca0012")
  print(nf.get_aero_from_airfoil(af, alpha=5, Re=1e6, model_size="xlarge"))
  ```
  → **EXPECT:** a dict of `CL`, `CD`, `CM`, plus an analysis-confidence value
  → **CROSS-CHECK:** compare against your C4 XFOIL numbers. They should be very close. **You have now, on day 4, established the benchmark you'll be measured against in December.**

### D-4: Version control

- [ ] **D8.** Create a **private** GitHub repo named `airfoil-surrogate` (goes public at M6)

- [ ] **D9.** Commit and push
  ```bash
  git add -A
  git commit -m "M0: environment setup"
  git remote add origin git@github.com:<you>/airfoil-surrogate.git
  git push -u origin main
  ```
  > HTTPS + a personal access token is fine if you don't want to set up SSH keys tonight.

- [ ] **D10.** Write `NOTES.md` entry.

---

## M0 COMPLETION GATE

Sign off only when every line is true:

- [ ] `wsl -l -v` → Ubuntu, VERSION 2
- [ ] `nvidia-smi` inside Ubuntu shows the 5090
- [ ] `uv --version` works
- [ ] `printf ... | xfoil` returns Cl ≈ 0.55 for NACA 0012 at α=5°, Re=1e6, no window
- [ ] `check_gpu.py` → capability (12,0) and three-digit TFLOP/s
- [ ] NeuralFoil returns a polar that agrees with XFOIL
- [ ] Repo pushed to GitHub with `NOTES.md` containing ≥4 entries

**Target: Fri 21 Aug. Sessions A–D should land it by Sun 16 Aug**, leaving all of next week as buffer. Use spare buffer on the UIUC database — download it into `data/raw/` and just *look* at the files. Open a few in a text editor. You'll meet the Selig-vs-Lednicer format mess there, and meeting it before you write a parser is much cheaper than meeting it during M2.

---

## What I'll help with, and how

You asked for guidance rather than automation, so: bring me **errors and concepts**, not tasks. Paste a traceback and I'll explain what it means and why. Ask "what is DVC actually doing" and I'll answer. But type the commands yourself — the muscle memory is the point, and it's what makes the MLOps course land in October instead of washing over you.

The one place I'd offer to write code outright is the M1 XFOIL driver's timeout-and-kill logic, because subprocess process-group handling is fiddly, non-obvious, and not really what you're here to learn. Even there, better if you draft it and I review.
