from pathlib import Path
import os
import subprocess
import sys
import threading
import tkinter as tk
from tkinter import messagebox, scrolledtext, ttk

ROOT_DIR = Path(__file__).resolve().parent
SCRIPTS_DIR = ROOT_DIR / "scripts"
DATASETS_DIR = ROOT_DIR / "Datasets"

CLEAN_DATA_FILE = DATASETS_DIR / "games_clean_model.csv"
SPLIT_READY_FILE = DATASETS_DIR / "processed_split" / "X_train.csv"
LOGREG_ARTIFACT = DATASETS_DIR / "model_outputs" / "artifacts" / "logistic_regression.joblib"
FEATURE_COLS_ARTIFACT = DATASETS_DIR / "model_outputs" / "artifacts" / "feature_columns.joblib"
CLUSTER_READY_FILE = DATASETS_DIR / "cluster_outputs" / "csv" / "cluster_profiles.csv"
HIGH_OWN_RULES_FILE = DATASETS_DIR / "rules_outputs" / "csv" / "high_ownership_rules.csv"
ASSOC_RULES_FILE = DATASETS_DIR / "rules_outputs" / "csv" / "association_rules.csv"


def check_prerequisites() -> dict[str, bool]:
    return {
        "clean": CLEAN_DATA_FILE.exists(),
        "split": SPLIT_READY_FILE.exists(),
        "models": LOGREG_ARTIFACT.exists() and FEATURE_COLS_ARTIFACT.exists(),
        "clusters": CLUSTER_READY_FILE.exists(),
        "rules": HIGH_OWN_RULES_FILE.exists() or ASSOC_RULES_FILE.exists(),
    }


def missing_prereqs_for(step_key: str, status: dict[str, bool]) -> list[str]:
    """Return ordered script keys required before step_key can run safely."""
    direct_deps: dict[str, list[str]] = {
        "clean_dataset": [],
        "split_and_encode": [] if status["clean"] else ["clean_dataset"],
        "train_models": [] if status["split"] else ["split_and_encode"],
        "evaluate_thresholds": [] if status["models"] else ["train_models"],
        "plot_thresholds": [] if status["models"] else ["train_models"],
        "cluster_games": [] if status["split"] else ["split_and_encode"],
        "mine_rules": [] if status["clean"] else ["clean_dataset"],
        "recommend_for_game": [
            *([] if status["models"] else ["train_models"]),
            *([] if status["clusters"] else ["cluster_games"]),
            *([] if status["rules"] else ["mine_rules"]),
        ],
    }

    order = [
        "clean_dataset",
        "split_and_encode",
        "train_models",
        "evaluate_thresholds",
        "plot_thresholds",
        "cluster_games",
        "mine_rules",
        "recommend_for_game",
    ]

    needed: set[str] = set(direct_deps.get(step_key, []))
    changed = True
    while changed:
        changed = False
        for item in list(needed):
            for parent in direct_deps.get(item, []):
                if parent not in needed:
                    needed.add(parent)
                    changed = True

    return [k for k in order if k in needed and k != step_key]


PIPELINE_STEPS: list[tuple[str, str, str, bool]] = [
    ("clean_dataset", "1. Clean Dataset", "clean_dataset.py", False),
    ("split_and_encode", "2. Split & Encode Features", "split_and_encode.py", False),
    ("train_models", "3. Train Models & Save .joblib", "train_models.py", False),
    ("evaluate_thresholds", "4. Evaluate Thresholds", "evaluate_thresholds.py", False),
    ("plot_thresholds", "5. Plot Threshold Curves", "plot_thresholds.py", False),
    ("cluster_games", "6. Cluster Games (k by silhouette)", "cluster_games.py", False),
    ("mine_rules", "7. Mine Association Rules", "mine_rules.py", False),
    ("recommend_for_game", "8. Interactive Game Advisor (console)", "recommend_for_game.py", True),
]


class PipelinePopupApp:
    def __init__(self, root: tk.Tk) -> None:
        self.root = root
        self.root.title("DS-341 Steam ML Pipeline & Advisor")
        self.root.geometry("860x600")
        self.is_running = False

        self.auto_run_prereqs = tk.BooleanVar(value=True)
        self.status_vars: dict[str, tk.StringVar] = {}
        self.step_map = {
            key: (label, script, interactive)
            for key, label, script, interactive in PIPELINE_STEPS
        }

        self._build_ui()
        self.refresh_status()

    def _build_ui(self) -> None:
        header = ttk.Frame(self.root, padding=10)
        header.pack(fill=tk.X)

        ttk.Label(
            header,
            text="Steam Catalog ML Pipeline Launcher",
            font=("Segoe UI", 13, "bold"),
        ).pack(anchor=tk.W)

        options_row = ttk.Frame(header)
        options_row.pack(fill=tk.X, pady=(6, 0))

        ttk.Checkbutton(
            options_row,
            text="Automatically run missing mandatory prerequisites first",
            variable=self.auto_run_prereqs,
        ).pack(side=tk.LEFT)

        ttk.Button(options_row, text="Refresh Data Status", command=self.refresh_status).pack(
            side=tk.RIGHT
        )

        grid_frame = ttk.LabelFrame(self.root, text="Pipeline Modules", padding=10)
        grid_frame.pack(fill=tk.X, padx=10, pady=(0, 8))

        for idx, (key, label, script_name, _) in enumerate(PIPELINE_STEPS):
            row = idx // 2
            col = (idx % 2) * 2

            btn = ttk.Button(
                grid_frame,
                text=f"{label} ({script_name})",
                command=lambda k=key: self.on_click_step(k),
            )
            btn.grid(row=row, column=col, sticky=tk.EW, padx=(0, 6), pady=4)

            state_var = tk.StringVar(value="Checking...")
            self.status_vars[key] = state_var
            ttk.Label(grid_frame, textvariable=state_var, width=18).grid(
                row=row, column=col + 1, sticky=tk.W, padx=(0, 14), pady=4
            )

        grid_frame.columnconfigure(0, weight=1)
        grid_frame.columnconfigure(2, weight=1)

        run_bar = ttk.Frame(self.root, padding=(10, 0, 10, 6))
        run_bar.pack(fill=tk.X)

        ttk.Button(
            run_bar,
            text="Run Full Batch Pipeline (Steps 1-7)",
            command=self.on_run_full_batch,
        ).pack(side=tk.LEFT)

        ttk.Button(run_bar, text="Run EDA", command=lambda: self._start_worker([("eda.py", False)])).pack(side=tk.LEFT, padx=6)
        ttk.Button(run_bar, text="Open Web App (Streamlit)", command=self.on_open_web_app).pack(side=tk.LEFT)

        ttk.Button(
            run_bar,
            text="Clear Log",
            command=self.clear_log,
        ).pack(side=tk.RIGHT)

        log_frame = ttk.LabelFrame(self.root, text="Execution Log", padding=8)
        log_frame.pack(fill=tk.BOTH, expand=True, padx=10, pady=(0, 10))

        self.log_box = scrolledtext.ScrolledText(
            log_frame, height=14, state=tk.DISABLED, font=("Consolas", 9)
        )
        self.log_box.pack(fill=tk.BOTH, expand=True)

    def append_log(self, text: str) -> None:
        def _write() -> None:
            self.log_box.configure(state=tk.NORMAL)
            self.log_box.insert(tk.END, text + ("\n" if not text.endswith("\n") else ""))
            self.log_box.see(tk.END)
            self.log_box.configure(state=tk.DISABLED)

        self.root.after(0, _write)

    def clear_log(self) -> None:
        self.log_box.configure(state=tk.NORMAL)
        self.log_box.delete("1.0", tk.END)
        self.log_box.configure(state=tk.DISABLED)

    def refresh_status(self) -> None:
        st = check_prerequisites()
        step_ready = {
            "clean_dataset": st["clean"],
            "split_and_encode": st["clean"],
            "train_models": st["split"],
            "evaluate_thresholds": st["models"],
            "plot_thresholds": st["models"],
            "cluster_games": st["split"],
            "mine_rules": st["clean"],
            "recommend_for_game": st["models"] and st["clusters"] and st["rules"],
        }
        for key, ready in step_ready.items():
            if key in self.status_vars:
                self.status_vars[key].set("Ready" if ready else "Needs prereqs")

    def _run_script_blocking(self, script_name: str, interactive: bool) -> int:
        script_path = SCRIPTS_DIR / script_name
        if not script_path.exists():
            self.append_log(f"[ERROR] Missing script: {script_path}")
            return 1

        self.append_log(f"--- Running {script_name} ---")
        if interactive and os.name == "nt":
            self.append_log(f"Opened interactive console for {script_name} (waiting for exit)...")
            proc = subprocess.run(
                [sys.executable, str(script_path)],
                cwd=str(ROOT_DIR),
                creationflags=subprocess.CREATE_NEW_CONSOLE,
            )
            self.append_log(f"--- Finished {script_name} (exit code {proc.returncode}) ---\n")
            return proc.returncode

        proc = subprocess.Popen(
            [sys.executable, "-u", str(script_path)],
            cwd=str(ROOT_DIR),
            stdout=subprocess.PIPE,
            stderr=subprocess.STDOUT,
            text=True,
            bufsize=1,
        )
        assert proc.stdout is not None
        for line in proc.stdout:
            self.append_log(line.rstrip("\r\n"))
        proc.wait()
        self.append_log(f"--- Finished {script_name} (exit code {proc.returncode}) ---\n")
        return proc.returncode

    def on_click_step(self, step_key: str) -> None:
        if self.is_running:
            messagebox.showinfo("Busy", "A pipeline task is already running.")
            return

        status = check_prerequisites()
        prereqs = missing_prereqs_for(step_key, status)
        label, script_name, interactive = self.step_map[step_key]

        queue: list[tuple[str, bool]] = []
        if prereqs:
            prereq_names = [self.step_map[p][1] for p in prereqs]
            if self.auto_run_prereqs.get():
                for p in prereqs:
                    _, p_script, p_inter = self.step_map[p]
                    queue.append((p_script, p_inter))
            else:
                messagebox.showwarning(
                    "Missing Prerequisites",
                    f"'{label}' requires missing outputs first:\n"
                    + "\n".join(f"• {n}" for n in prereq_names)
                    + "\n\nEnable auto-run prerequisites or run those steps first.",
                )
                return

        queue.append((script_name, interactive))
        self._start_worker(queue)

    def on_open_web_app(self) -> None:
        if not check_prerequisites()["clusters"] or not check_prerequisites()["models"]:
            messagebox.showwarning("Not ready", "Run the pipeline (steps 1-7) first.")
            return
        subprocess.Popen([sys.executable, "-m", "streamlit", "run", str(ROOT_DIR / "app.py")], cwd=str(ROOT_DIR))
        self.append_log("Started Streamlit web app (opens in your browser).")

    def on_run_full_batch(self) -> None:
        if self.is_running:
            messagebox.showinfo("Busy", "A pipeline task is already running.")
            return

        batch_keys = [
            "clean_dataset",
            "split_and_encode",
            "train_models",
            "evaluate_thresholds",
            "plot_thresholds",
            "cluster_games",
            "mine_rules",
        ]
        queue = [(self.step_map[k][1], self.step_map[k][2]) for k in batch_keys]
        self._start_worker(queue)

    def _start_worker(self, queue: list[tuple[str, bool]]) -> None:
        self.is_running = True

        def _worker() -> None:
            try:
                for script_name, interactive in queue:
                    code = self._run_script_blocking(script_name, interactive)
                    if code != 0:
                        self.append_log(f"[STOPPED] '{script_name}' exited with code {code}.")
                        break
            finally:
                self.is_running = False
                self.root.after(0, self.refresh_status)

        threading.Thread(target=_worker, daemon=True).start()


def main() -> None:
    root = tk.Tk()
    PipelinePopupApp(root)
    root.mainloop()


if __name__ == "__main__":
    main()
