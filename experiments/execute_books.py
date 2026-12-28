"""Validate public sources, execute offline reports and retain private outputs outside Git."""

import argparse
import hashlib
import json

import nbformat as nb
from run import ROOT


def sources(notebook):
    cells = [(c.cell_type, c.source) for c in notebook.cells]
    return hashlib.sha256(json.dumps(cells, ensure_ascii=False).encode()).hexdigest()


def run_local(book, folder):
    from contextlib import chdir

    from IPython.core.interactiveshell import InteractiveShell
    from IPython.utils.capture import capture_output

    shell = InteractiveShell.instance()
    shell.reset(new_session=True)
    count = 0
    with chdir(folder):
        for cell in book.cells:
            if cell.cell_type != "code":
                continue
            with capture_output() as cap:
                result = shell.run_cell(cell.source)
            result.raise_error()
            count += 1
            cell.execution_count = count
            cell.outputs = [
                nb.v4.new_output("display_data", data=obj.data, metadata=obj.metadata)
                for obj in cap.outputs
            ]
            for name in ("stdout", "stderr"):
                if stream := getattr(cap, name):
                    cell.outputs.append(
                        nb.v4.new_output("stream", name=name, text=stream)
                    )
    return book


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--check-only", action="store_true")
    parser.add_argument(
        "--in-process", action="store_true", help="Use IPython without kernel sockets"
    )
    args = parser.parse_args()
    books = sorted(ROOT.glob("*/notebooks/*_public_*.ipynb")) + [
        ROOT / "experiments/Results.ipynb"
    ]
    if len(books) != 8:
        raise ValueError("Expected eight public notebooks")
    for path in books:
        public = nb.read(path, as_version=4)
        nb.validate(public)
        if any(
            c.get("outputs")
            or c.get("execution_count") is not None
            or c.get("attachments")
            for c in public.cells
        ):
            raise ValueError(f"Public outputs or attachments in {path}")
        stamp = sources(public)
        if not args.check_only:
            from copy import deepcopy

            if args.in_process:
                executed = run_local(deepcopy(public), path.parent)
            else:
                from nbclient import NotebookClient

                executed = NotebookClient(
                    deepcopy(public), timeout=120, kernel_name="python3"
                ).execute(cwd=str(path.parent))
            nb.validate(executed)
            if stamp != sources(executed):
                raise RuntimeError("Notebook source changed")
            if any(
                c.execution_count is None
                for c in executed.cells
                if c.cell_type == "code"
            ):
                raise RuntimeError("Unexecuted cell")
            dest = ROOT / ".experiments/executed" / path.relative_to(ROOT)
            dest.parent.mkdir(parents=True, exist_ok=True)
            nb.write(executed, dest)
        print(path.relative_to(ROOT), len(public.cells), stamp[:12], flush=True)


if __name__ == "__main__":
    main()
