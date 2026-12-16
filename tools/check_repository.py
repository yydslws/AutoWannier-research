"""Validate experiment registration and repository-local Markdown references."""
from pathlib import Path
import re
import subprocess
from urllib.parse import unquote, urlsplit

ROOT = Path(__file__).resolve().parents[1]
GROUPS = set("""
agent ao-target-coverage bulk-3d campaign-20261128 capacity-selection
data-engine disentanglement entangled-auto final-validation gap-capacity-audit
joint-checkpoints log-spread reproduction restart restart-e3 sparse-m0
sparse-m1 training-band-overlap x2_tail
""".split())
SOURCE = {".md", ".csv", ".jl", ".py", ".sh", ".pbs", ".toml"}


def check_experiments(root, groups=GROUPS):
    base = root / "experiments"
    actual = {p.name for p in base.iterdir() if p.is_dir() and p.name != "__pycache__"}
    for name in sorted(actual ^ groups):
        yield f"Unexpected or missing experiment group: {name}"
    registered = set((root / "tools/experiment-artifacts.txt").read_text().splitlines())
    for path in base.rglob("*"):
        rel = path.relative_to(base)
        if not path.is_file() or ("__pycache__" in rel.parts and path.suffix == ".pyc"):
            continue
        if path.suffix in SOURCE or (path.suffix == ".json" and "configs" in rel.parts):
            continue
        if rel.as_posix() not in registered:
            yield f"Unregistered experiment artifact: {rel}"
    for name in sorted(registered):
        if not (base / name).is_file():
            yield f"Missing registered artifact: {name}"


def headings(path):
    ids = set()
    for title in re.findall(r"^#{1,6}\s+(.+)$", path.read_text(), re.M):
        slug = re.sub(r"[^\w -]", "", title.lower()).replace(" ", "-")
        anchor = slug
        count = 0
        while anchor in ids:
            count += 1
            anchor = f"{slug}-{count}"
        ids.add(anchor)
    return ids


def check_links(root, documents):
    for doc in documents:
        if not doc.is_file():
            yield f"Missing document: {doc.relative_to(root)}"
            continue
        code = False
        for number, line in enumerate(doc.read_text().splitlines(), 1):
            if line.lstrip().startswith(("```", "~~~")):
                code = not code
                continue
            if code:
                continue
            for target in re.findall(r"\]\(([^)\s]+)", line):
                url = urlsplit(target)
                if url.scheme or url.netloc or url.path.startswith("/home/"):
                    continue
                dest = (doc.parent / unquote(url.path)).resolve() if url.path else doc
                location = f"{doc.relative_to(root)}:{number}: {target}"
                if not dest.is_relative_to(root) or not dest.exists():
                    yield f"Broken link: {location}"
                elif url.fragment and dest.suffix == ".md" and unquote(url.fragment) not in headings(dest):
                    yield f"Broken heading: {location}"


def check():
    names = subprocess.check_output(
        ["git", "ls-files", "-z", "--cached", "--others", "--exclude-standard", "*.md"],
        cwd=ROOT, text=True,
    )
    deleted = set(
        subprocess.check_output(
            ["git", "ls-files", "-z", "--deleted", "*.md"],
            cwd=ROOT, text=True,
        ).split("\0")
    )
    documents = [ROOT / name for name in names.split("\0") if name and name not in deleted]
    errors = list(check_experiments(ROOT))
    errors.extend(check_links(ROOT, documents))
    if errors:
        raise SystemExit("\n".join(errors))
    print(f"Checked {len(GROUPS)} experiment groups and {len(documents)} Markdown documents.")


if __name__ == "__main__":
    check()
