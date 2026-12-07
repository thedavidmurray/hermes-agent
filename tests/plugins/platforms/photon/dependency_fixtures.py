"""Minimal on-disk SDK fixtures for Photon structural readiness checks."""
from __future__ import annotations

import json
from pathlib import Path


def seed_ready_dependencies(sidecar_dir: Path) -> None:
    """Declare and create both SDK runtime entries without installing packages."""
    for name in ("spectrum-ts", "@spectrum-ts/imessage"):
        package = sidecar_dir / "node_modules" / name
        entry = package / "dist" / "index.js"
        entry.parent.mkdir(parents=True, exist_ok=True)
        (package / "package.json").write_text(
            json.dumps({
                "name": name,
                "type": "module",
                "exports": {".": {"import": "./dist/index.js"}},
            }),
            encoding="utf-8",
        )
        entry.write_text("export {};\n", encoding="utf-8")