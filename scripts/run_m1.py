import argparse
from pathlib import Path
from airfoil_surrogate.xfoil import run_polar_from_dat, preflight
import numpy as np
import os
import tomllib
import csv

def resolve_xfoil_bin(cli_value: str | None = None) -> Path:
    if cli_value:
        return Path(cli_value).expanduser()
    if env := os.environ.get("XFOIL_BIN"):
        return Path(env).expanduser()
    cfg = Path("configs/paths.toml")
    if cfg.is_file():
        with cfg.open("rb") as f:          # tomllib needs binary mode
            return Path(tomllib.load(f)["xfoil_bin"]).expanduser()
    raise SystemExit("No XFOIL binary configured. Set XFOIL_BIN or configs/paths.toml.")


def load_airfoil_profiles(config_path: Path) -> list[str]:
    """Reads profile filenames from config file, ignoring whitespace and trailing comments."""
    profiles = []
    if not config_path.is_file():
        raise FileNotFoundError(f"Config file not found at: {config_path}")

    with config_path.open("r") as f:
        for line in f:
            # Strip trailing comments (everything after '#') and whitespace
            clean_line = line.split("#")[0].strip()
            if clean_line:  # Ignore empty lines
                profiles.append(clean_line)

    return profiles

def run_m1(
    re: float, alpha_min: float, alpha_max: float, alpha_step: float,
    n_panels: int | None, no_retry: bool, out: Path, xfoil_bin: Path
):
    """Main logic for M1 computation."""
    # Ensure the parent directory exists (e.g., data/processed/)
    out.parent.mkdir(parents=True, exist_ok=True)

    print(f"Running M1 with Re={re}")
    print(
        f"Alpha sweep: {alpha_min} to {alpha_max} (step size: {alpha_step})"
    )
    print(f"Output destination: {out}")

    # Load profile filenames from configs/airfoils_m1.txt
    config_file = Path("configs/airfoils_m1.txt")
    profiles = load_airfoil_profiles(config_file)

    print(f"Loaded {len(profiles)} profiles: {profiles}")

    # Ensure output directory exists
    out.parent.mkdir(parents=True, exist_ok=True)

    #create alpha array based on the provided min, max, and step values.
    alphas = np.arange(alpha_min, alpha_max + alpha_step, alpha_step)
    
    preflight(xfoil_bin=xfoil_bin, tol=0.002)
    row_list =[]
    # Loop through profiles to perform sweep
    for profile in profiles:
        print(f"Processing profile: {profile}")
        dat = Path(f"data/raw/uiuc/{profile}")
        rows, meta = run_polar_from_dat(dat, re, alphas,
                xfoil_bin=xfoil_bin, n_panels=n_panels,
                retry=not no_retry, timeout_s=120)
        print(f"    {meta['n_converged']}/{meta['n_requested']} converged "
              f"in {meta['runtime_s']}s")
        for r in rows:
            row_list.append({
                "airfoil": profile,
                "re": re,
                "mach": meta["mach"],
                **r,
                "timed_out": meta["timed_out"],
                "exit_code": meta["exit_code"],
                "runtime_s": meta["runtime_s"],
                "name_sanitized": meta["name_sanitized"],
            })
    
    if row_list:
        with open(out, "w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(row_list[0].keys()))
            writer.writeheader()
            writer.writerows(row_list)
    print(f"Wrote {len(row_list)} rows to {out}")


#Create a main function that parses command line arguments for Reynolds number, alpha range, and output file path.
def main():
    parser = argparse.ArgumentParser(
        description="Run M1 aerodynamic analysis sweep."
    )

    parser.add_argument(
        "--re",
        type=float,
        required=True,
        help="Reynolds number (e.g., 1e6)",
    )
    parser.add_argument(
        "--alpha-min",
        type=float,
        required=True,
        help="Minimum angle of attack (alpha)",
    )
    parser.add_argument(
        "--alpha-max",
        type=float,
        required=True,
        help="Maximum angle of attack (alpha)",
    )
    parser.add_argument(
        "--alpha-step",
        type=float,
        default=0.5,
        help="Step size for alpha sweep",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Path to output CSV file",
    )

    parser.add_argument(
        "--xfoil-bin",
        type=Path,
        required=False,
        help="Path to XFOIL binary",
    )
    parser.add_argument("--n-panels", type=int, default=None)
    parser.add_argument("--no-retry", action="store_true")


    args = parser.parse_args()

    #after parsing the arguments, call the run_m1 function with the provided parameters.
    run_m1(
        re=args.re,
        alpha_min=args.alpha_min,
        alpha_max=args.alpha_max,
        alpha_step=args.alpha_step,
        n_panels=args.n_panels,
        no_retry=args.no_retry,
        out=args.out,
        xfoil_bin=resolve_xfoil_bin(args.xfoil_bin)
        )



if __name__ == "__main__":
    main()