"""Repository hygiene checks for the Handwritten Digit Recognizer.

Run it from the project folder before pushing:

    python scripts/check_repo.py

ERRORS make the script exit with code 1 (and fail CI):
  - a Python file has a syntax error
  - a tracked file matches a .gitignore rule (virtual environment, cache,
    notebook, dataset, credentials, IDE or coding-agent settings, ...)
  - a model file is outside models/ or a chart image is outside results/
  - a file is larger than 50 MB (GitHub rejects files above 100 MB)
  - a third-party import is missing from the requirements files
  - .gitignore would hide one of the required models or charts

WARNINGS never fail the check. They list deliverables that are not in the
repository yet, which is expected while the project is under development.

Only the Python standard library and git are needed.
"""

import ast
import os
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

MAX_FILE_MB = 50   # GitHub warns above 50 MB and refuses pushes above 100 MB
WARN_FILE_MB = 25

MODEL_SUFFIXES = {".pkl", ".joblib", ".keras", ".h5", ".hdf5"}
IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".gif", ".svg"}
MODEL_FOLDER = "models"
IMAGE_FOLDERS = {"results", "docs"}

# Deliverables described in README.md, with the pair responsible for each one.
TRAINING_SCRIPTS = {
    "train_baseline.py": "Pair 2",
    "train_cnn.py": "Pair 3",
}
ARTIFACTS = {
    "models/baseline_model.pkl": "Pair 2 (train_baseline.py)",
    "models/cnn_model.keras": "Pair 3 (train_cnn.py)",
    "results/cnn_training_curve.png": "Pair 3 (train_cnn.py)",
    "results/confusion_matrix.png": "Pair 5 (python evaluate.py)",
}

# Import names that differ from the name used in requirements.txt.
IMPORT_TO_PACKAGE = {
    "PIL": "pillow",
    "sklearn": "scikit-learn",
    "streamlit_drawable_canvas": "streamlit-drawable-canvas",
}
RUNTIME_REQUIREMENTS = "requirements.txt"
DEV_REQUIREMENTS = "requirements-dev.txt"   # may only be used by tests/ and scripts/
DEV_FOLDERS = ("tests/", "scripts/")


class Report:
    def __init__(self):
        self.errors = []
        self.warnings = []

    def error(self, message, path=None, line=None):
        self.errors.append((message, path, line))

    def warning(self, message, path=None, line=None):
        self.warnings.append((message, path, line))


def git(*args):
    result = subprocess.run(
        ["git", *args], cwd=ROOT, capture_output=True, text=True, encoding="utf-8"
    )
    if result.returncode not in (0, 1):
        sys.exit(f"git {' '.join(args)} failed: {result.stderr.strip()}")
    return result


def tracked_files():
    """Files committed (or staged) in git that still exist on disk."""
    names = git("ls-files", "-z").stdout.split("\0")
    return [name for name in names if name and (ROOT / name).is_file()]


def normalise(package):
    return package.strip().lower().replace("_", "-")


def read_requirements(filename):
    path = ROOT / filename
    if not path.is_file():
        return None
    packages = set()
    for line in path.read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if not line or line.startswith("-"):
            continue
        for separator in "=<>!~[; ":
            line = line.split(separator, 1)[0]
        packages.add(normalise(line))
    return packages


def check_syntax_and_imports(files, report):
    python_files = [name for name in files if name.endswith(".py")]
    local_modules = {Path(name).stem for name in python_files}
    local_modules |= {name.split("/", 1)[0] for name in files if "/" in name}

    runtime = read_requirements(RUNTIME_REQUIREMENTS)
    dev = read_requirements(DEV_REQUIREMENTS) or set()
    if runtime is None:
        report.error(f"{RUNTIME_REQUIREMENTS} is missing.")
        runtime = set()

    for name in python_files:
        try:
            source = (ROOT / name).read_text(encoding="utf-8")
            tree = ast.parse(source, filename=name)
        except UnicodeDecodeError:
            report.error("File is not valid UTF-8 text.", name)
            continue
        except SyntaxError as exc:
            report.error(f"Syntax error: {exc.msg}", name, exc.lineno)
            continue

        allowed = runtime | dev if name.startswith(DEV_FOLDERS) else runtime
        for node in ast.walk(tree):
            if isinstance(node, ast.Import):
                modules = [alias.name for alias in node.names]
            elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                modules = [node.module]
            else:
                continue
            for module in modules:
                top = module.split(".", 1)[0]
                if top in sys.stdlib_module_names or top in local_modules:
                    continue
                package = normalise(IMPORT_TO_PACKAGE.get(top, top))
                if package not in allowed:
                    where = RUNTIME_REQUIREMENTS
                    if name.startswith(DEV_FOLDERS):
                        where += f" or {DEV_REQUIREMENTS}"
                    report.error(
                        f"'import {top}' needs '{package}' in {where}.", name, node.lineno
                    )
    return len(python_files)


def check_ignored_but_tracked(report):
    result = git("ls-files", "-z", "--cached", "--ignored", "--exclude-standard")
    for name in filter(None, result.stdout.split("\0")):
        rule = git("check-ignore", "--no-index", "-v", name).stdout.split("\t", 1)[0]
        report.error(
            f"Tracked file matches the ignore rule '{rule}'. Remove it from git with "
            f"'git rm --cached \"{name}\"' (the local copy is kept).",
            name,
        )


def check_artifact_locations(files, report):
    for name in files:
        path = Path(name)
        suffix = path.suffix.lower()
        if suffix in MODEL_SUFFIXES and path.parent.as_posix() != MODEL_FOLDER:
            report.error(f"Model files belong directly in {MODEL_FOLDER}/.", name)
        if suffix in IMAGE_SUFFIXES and path.parts[0] not in IMAGE_FOLDERS:
            folders = " or ".join(f"{folder}/" for folder in sorted(IMAGE_FOLDERS))
            report.error(f"Images belong in {folders}.", name)


def check_file_sizes(files, report):
    for name in files:
        size_mb = (ROOT / name).stat().st_size / 1_000_000
        if size_mb > MAX_FILE_MB:
            report.error(
                f"File is {size_mb:.1f} MB (limit {MAX_FILE_MB} MB). Save scikit-learn "
                "models with joblib.dump(model, path, compress=3).",
                name,
            )
        elif size_mb > WARN_FILE_MB:
            report.warning(f"File is {size_mb:.1f} MB, close to the {MAX_FILE_MB} MB limit.", name)


def check_deliverables(files, report):
    tracked = set(files)
    for name in ARTIFACTS:
        if git("check-ignore", "--no-index", "-q", name).returncode == 0:
            report.error(".gitignore would hide this required file. Fix the ignore rules.", name)

    for name, owner in TRAINING_SCRIPTS.items():
        implemented = False
        if name in tracked:
            try:
                tree = ast.parse((ROOT / name).read_text(encoding="utf-8"))
                # A file holding only a docstring does not count as an implementation.
                implemented = any(
                    not (isinstance(node, ast.Expr) and isinstance(node.value, ast.Constant))
                    for node in tree.body
                )
            except (SyntaxError, UnicodeDecodeError):
                implemented = True   # already reported as an error above
        if not implemented:
            report.warning(f"Not implemented yet (owner: {owner}).", name)

    for name, owner in ARTIFACTS.items():
        if name not in tracked:
            report.warning(f"Not committed yet (expected from {owner}).", name)


def annotation(kind, message, path, line):
    """Format a message so GitHub Actions shows it on the pull request."""
    location = ""
    if path:
        location = f" file={path}" + (f",line={line}" if line else "")
    message = message.replace("%", "%25").replace("\n", "%0A")
    return f"::{kind}{location}::{message}"


def plain(label, message, path, line):
    location = f"{path}:{line}: " if path and line else f"{path}: " if path else ""
    return f"  {label} {location}{message}"


def print_report(report, python_count, file_count):
    in_ci = os.environ.get("GITHUB_ACTIONS") == "true"
    print(f"Checked {file_count} tracked files ({python_count} Python files).\n")

    for kind, label, items in (
        ("error", "ERROR  ", report.errors),
        ("warning", "WARNING", report.warnings),
    ):
        for message, path, line in items:
            print(annotation(kind, message, path, line) if in_ci else plain(label, message, path, line))

    print(f"\n{len(report.errors)} error(s), {len(report.warnings)} warning(s).")
    if report.warnings and not report.errors:
        print("Warnings are reminders about missing deliverables and do not fail the check.")

    summary = os.environ.get("GITHUB_STEP_SUMMARY")
    if summary:
        with open(summary, "a", encoding="utf-8") as handle:
            handle.write("## Repository hygiene\n\n")
            handle.write(f"{len(report.errors)} error(s), {len(report.warnings)} warning(s).\n\n")
            if report.errors or report.warnings:
                handle.write("| Level | File | Message |\n| --- | --- | --- |\n")
                for level, items in (("Error", report.errors), ("Warning", report.warnings)):
                    for message, path, line in items:
                        where = f"{path}:{line}" if path and line else path or "-"
                        handle.write(f"| {level} | `{where}` | {message} |\n")


def main():
    report = Report()
    files = tracked_files()
    python_count = check_syntax_and_imports(files, report)
    check_ignored_but_tracked(report)
    check_artifact_locations(files, report)
    check_file_sizes(files, report)
    check_deliverables(files, report)
    print_report(report, python_count, len(files))
    return 1 if report.errors else 0


if __name__ == "__main__":
    sys.exit(main())
