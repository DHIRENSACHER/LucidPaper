#!/usr/bin/env python3
"""
LucidPaper Launcher
Runs the unified LucidPaper Suite (all-in-one port 5020) and/or standalone Proofreading Suite (port 5021).

Usage:
    python3 run.py                # Runs the unified suite on port 5020 (recommender + proofreader combined)
    python3 run.py --all          # Runs both 5020 (unified) and 5021 (standalone proofreader)
    python3 run.py --proofread    # Runs standalone Proofreading Suite only (port 5021)
"""
import argparse
import os
import subprocess
import sys
import time

ROOT_DIR = os.path.dirname(os.path.abspath(__file__))


def run_service(cmd, cwd, env=None):
    merged_env = os.environ.copy()
    if env:
        merged_env.update(env)
    return subprocess.Popen(cmd, cwd=cwd, env=merged_env)


def main():
    parser = argparse.ArgumentParser(description="LucidPaper Academic Research Suite Launcher")
    parser.add_argument("--unified", action="store_true", help="Launch Unified LucidPaper Suite on port 5020 (default)")
    parser.add_argument("--proofread", action="store_true", help="Launch standalone Proofreading Suite on port 5021")
    parser.add_argument("--all", action="store_true", help="Launch both unified suite (5020) and standalone proofreader (5021)")
    parser.add_argument("--port", type=int, default=5020, help="Port for Unified Suite (default: 5020)")
    parser.add_argument("--port-proof", type=int, default=5021, help="Port for standalone Proofreading Suite (default: 5021)")
    args = parser.parse_args()

    launch_unified = args.all or (not args.proofread)
    launch_proof = args.all or args.proofread

    procs = []

    print("=" * 60)
    print("                LucidPaper Research Suite")
    print("=" * 60)

    try:
        if launch_unified:
            rec_dir = os.path.join(ROOT_DIR, "JournalRecommender")
            print(f"[*] Starting Unified LucidPaper Suite on http://localhost:{args.port} ...")
            print("    Includes: Journal Discovery, ICML Evaluation, Keyword Cloud, & Federated Proofreader")
            p_rec = run_service(
                [sys.executable, "app_flask.py"],
                cwd=rec_dir,
            )
            procs.append(("Unified LucidPaper Suite", p_rec))

        if launch_proof:
            proof_dir = os.path.join(ROOT_DIR, "ProofreadingSuite")
            print(f"[*] Starting Standalone Proofreading Suite on http://localhost:{args.port_proof} ...")
            p_proof = run_service(
                [sys.executable, "app.py"],
                cwd=proof_dir,
                env={"PORT": str(args.port_proof)},
            )
            procs.append(("Standalone Proofreading Suite", p_proof))

        print("-" * 60)
        print("Both services are running. Press Ctrl+C to stop.")
        print("-" * 60)

        while True:
            time.sleep(1)
            for name, p in procs:
                if p.poll() is not None:
                    print(f"[!] {name} stopped with exit code {p.returncode}")
                    return

    except KeyboardInterrupt:
        print("\nStopping LucidPaper services...")
        for name, p in procs:
            p.terminate()
            try:
                p.wait(timeout=3)
            except subprocess.TimeoutExpired:
                p.kill()
        print("All services stopped.")


if __name__ == "__main__":
    main()
