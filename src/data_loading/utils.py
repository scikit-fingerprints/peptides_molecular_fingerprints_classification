from pathlib import Path


def load_aminoseqs_from_file(filepath: str | Path) -> list[str]:
    aminosequences = []
    with open(filepath) as file:
        for line in file:
            if line.startswith(">") or not line.strip():
                continue
            aminosequences.append(line.strip())

    return aminosequences
