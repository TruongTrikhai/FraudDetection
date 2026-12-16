"""Generate a standalone replay, then optionally publish five public files."""

import argparse
import json
import shutil
import tempfile
from pathlib import Path

from app.demo import REFERENCE, DemoScorer, transactions

ROOT = Path(__file__).resolve().parents[1]
SPACE = "fraud-detection-demo"


def package(folder):
    """Export only derived fields from generated transactions. No IDs or input files."""
    model = DemoScorer()
    rows = []
    for index, raw in enumerate(transactions(0)):
        prior = index // 80
        history = dict(is_missing_uid=False, is_new_uid=prior == 0, uid_txn_count_1h=prior)
        decision = model.score(raw, history)
        rows.append(
            {
                "amount": raw["TransactionAmt"],
                "prior": prior,
                "risk": decision.fraud_probability,
                "action": decision.action,
                "weights": [[r.label, r.contribution] for r in decision.explanation.reasons],
                "base": decision.explanation.base_value,
            }
        )
    payload = dict(rows=rows, reference=REFERENCE, costs=model.policy[0], step=model.policy[1])
    (folder / "replay.js").write_text(
        "const replay = " + json.dumps(payload, separators=(",", ":"), allow_nan=False) + ";",
        encoding="utf-8",
    )
    for name in ("index.html", "demo.js", "style.css"):
        shutil.copyfile(ROOT / "deploy" / name, folder / name)
    shutil.copyfile(ROOT / "deploy/SPACE.md", folder / "README.md")
    return {"index.html", "demo.js", "style.css", "replay.js", "README.md"}


def publish(folder, files, owner):
    from huggingface_hub import HfApi

    api = HfApi()
    if api.whoami()["name"] != owner:
        raise ValueError("The logged-in user must match --owner")
    repo = f"{owner}/{SPACE}"
    target = dict(repo_id=repo, repo_type="space")
    if not api.repo_exists(**target):
        api.create_repo(**target, space_sdk="static", private=False)
    info = api.space_info(repo)
    existing = {entry.rfilename for entry in info.siblings}
    if info.private or info.sdk != "static" or existing - files - {".gitattributes"}:
        raise ValueError("Refusing to change a private or unrelated Space")
    if existing - {".gitattributes", "README.md"}:
        template = existing == {".gitattributes", "index.html", "style.css", "README.md"}
        filename = "index.html" if template else "README.md"
        marker = "Welcome to your static Space!" if template else "TruongTrikhai/FraudDetection"
        card = Path(api.hf_hub_download(**target, filename=filename, revision=info.sha))
        if marker not in card.read_text(encoding="utf-8"):
            raise ValueError("Space does not belong to this project")
    result = api.upload_folder(
        **target,
        folder_path=folder,
        parent_commit=info.sha,
        commit_message="Publish the synthetic M4 transaction dashboard",
    )
    print(f"https://huggingface.co/spaces/{repo} revision {result.oid}")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--owner", help="Publish to this authenticated Hugging Face account")
    parser.add_argument("--preview", type=Path, help="Write a local preview to a new directory")
    args = parser.parse_args()
    if args.preview:
        args.preview.mkdir(parents=True, exist_ok=False)
        package(args.preview)
        return
    with tempfile.TemporaryDirectory() as tmp:
        folder = Path(tmp)
        files = package(folder)
        print(f"Staged {len(files)} public files")
        if args.owner:
            publish(folder, files, args.owner)


if __name__ == "__main__":
    main()
