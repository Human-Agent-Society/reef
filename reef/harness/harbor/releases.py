"""Match a workspace upload to a read-only Harbor release installed by the deployment.

Only the digest and workspace scope go into work. The uploaded bytes never become a host path, agent
import, or Compose input. Each worker independently verifies its copy before launching a trial.
"""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import stat
import struct
import zipfile
import zlib
from pathlib import Path
from typing import Any

import yaml

from reef.artifact.files import ArtifactFiles, directory_checksum, path_order
from reef.core.values import strict_json_object

PACKAGE = "reef-harbor-package"
COMPOSE = ("compose.yaml", "compose.yml", "docker-compose.yaml", "docker-compose.yml")
MAX_BYTES = 100 * 1024 * 1024


def scope_of(owner: str) -> str:
    """Use a workspace's exact name as data, never as a path component."""
    return hashlib.sha256(owner.encode()).hexdigest()


def catalog() -> Path:
    """The operator's read-only release mount. An unset mount disables package admission."""
    path = Path(os.environ.get("REEF_HARBOR_RELEASES", ""))
    if not path.is_absolute() or not path.is_dir():
        raise ValueError("Harbor package evaluation requires a deployment release catalog")
    return path


def check_zip_directory(data: bytes) -> None:
    """Bound the allocation in ZipFile, which reads every record even if the declared count is smaller.

    A package fits in a single standard ZIP. Allow 1000 files and up to 2000 total entries.
    Each central directory header has 46 fixed bytes and three variable length fields.
    """
    end = data.rfind(b"PK\x05\x06", max(0, len(data) - 65557))
    if end < 0 or end + 22 > len(data):
        raise ValueError("invalid Harbor ZIP central directory")
    disk, start_disk, on_disk, count, size, offset, comment = struct.unpack_from("<4H2IH", data, end + 4)
    if (
        disk
        or start_disk
        or on_disk != count
        or count > 2000
        or offset + size != end
        or end + 22 + comment != len(data)
        or (end >= 20 and data[end - 20 : end - 16] == b"PK\x06\x07")
    ):
        raise ValueError("invalid or oversized Harbor ZIP central directory")
    for _ in range(count):
        if offset + 46 > end or not data.startswith(b"PK\x01\x02", offset):
            raise ValueError("invalid Harbor ZIP central directory entry")
        offset += 46 + sum(struct.unpack_from("<3H", data, offset + 28))
    if offset != end:
        raise ValueError("inconsistent Harbor ZIP central directory count")


def package_digest(files: ArtifactFiles) -> str:
    """Return the same directory checksum for a directory and its ZIP, without extracting user files."""
    paths = files.paths()
    if not 1 <= len(paths) <= 1000:
        raise ValueError("a Harbor package needs 1 to 1000 files")
    if len(paths) != 1 or not paths[0].lower().endswith(".zip"):
        return files.checksum()
    data = files.read_bytes(paths[0])
    if len(data) > 64 * 1024 * 1024:
        raise ValueError("a Harbor ZIP exceeds 64 MiB")
    check_zip_directory(data)
    try:
        with zipfile.ZipFile(io.BytesIO(data)) as archive:
            entries = [entry for entry in archive.infolist() if not entry.is_dir()]
            if not 1 <= len(entries) <= 1000 or sum(entry.file_size for entry in entries) > MAX_BYTES:
                raise ValueError("invalid Harbor ZIP size or file count")
            folder = entries[0].filename.split("/")[0] + "/"
            prefix = folder if all(entry.filename.startswith(folder) for entry in entries) else ""
            hashes = {}
            for entry in entries:
                name = entry.filename.removeprefix(prefix)
                if (
                    entry.orig_filename != entry.filename
                    or not all(part not in ("", ".", "..") for part in entry.filename.split("/"))
                    or "\\" in name
                    or name in hashes
                    or entry.flag_bits & 1
                    or entry.compress_type not in (zipfile.ZIP_STORED, zipfile.ZIP_DEFLATED)
                    or stat.S_IFMT(entry.external_attr >> 16) not in (0, stat.S_IFREG)
                ):
                    raise ValueError("invalid path or member in Harbor ZIP")
                with archive.open(entry) as stream:
                    digest = hashlib.sha256()
                    while chunk := stream.read(1024 * 1024):
                        digest.update(chunk)
                    hashes[name] = digest.hexdigest()
    except (zipfile.BadZipFile, EOFError, NotImplementedError, zlib.error) as exc:
        raise ValueError("invalid Harbor ZIP") from exc
    pairs = [(path, hashes[path]) for path in sorted(hashes, key=path_order)]
    return "sha256:" + hashlib.sha256(json.dumps(pairs).encode()).hexdigest()


def release_root(scope: str, digest: str) -> Path:
    """Check the grant and all the files again on this host. Removal revokes new attempts."""
    if not re.fullmatch("[0-9a-f]{64}", scope) or not re.fullmatch("sha256:[0-9a-f]{64}", digest):
        raise ValueError("invalid Harbor release identity")
    mount = catalog()
    path = mount / scope / digest[7:]
    if path.parent.is_symlink() or path.is_symlink() or not path.is_dir():
        raise ValueError(f"Harbor release {digest} is not approved for this workspace")
    for entry in path.rglob("*"):
        if entry.is_symlink() or not (entry.is_dir() or entry.is_file()):
            raise ValueError("Harbor releases contain only directories and regular files")
    if directory_checksum(path) != digest:
        raise ValueError("the approved Harbor release changed")
    return path


def overlay(root: Path) -> dict[str, Any]:
    """Build a private network and bounded read-only services. Never forward a raw Compose document."""
    paths = [root / name for name in COMPOSE if (root / name).is_file()]
    result: dict[str, Any] = {"networks": {"default": {"internal": True}}, "services": {}}
    if not paths:
        return result
    if len(paths) != 1 or paths[0].stat().st_size > 65536:
        raise ValueError("expected one Compose document up to 64 KiB")
    try:
        document = yaml.safe_load(paths[0].read_bytes())
    except yaml.YAMLError as exc:
        raise ValueError("invalid Harbor Compose document") from exc
    if not isinstance(document, dict) or document.keys() != {"services"}:
        raise ValueError("only the Compose services mapping is supported")
    services = document["services"]
    if not isinstance(services, dict) or not 1 <= len(services) <= 8:
        raise ValueError("expected 1 to 8 application services")
    for name, spec in services.items():
        if not isinstance(name, str) or not re.fullmatch("[a-z][a-z0-9-]{0,62}", name) or name == "main":
            raise ValueError("invalid service name or attempted replacement of main")
        if not isinstance(spec, dict) or spec.keys() - {"image", "command", "environment"}:
            raise ValueError("each approved service takes image, optional command and environment only")
        image = spec.get("image")
        if not isinstance(image, str) or not re.fullmatch(r"[a-z0-9./:_-]+@sha256:[0-9a-f]{64}", image):
            raise ValueError("each service needs an image pinned by SHA-256")
        command, env = spec.get("command", []), spec.get("environment", {})
        if not isinstance(command, list) or not all(isinstance(arg, str) and "$" not in arg for arg in command):
            raise ValueError("a service command must be a literal argument list")
        if not isinstance(env, dict) or not all(
            isinstance(key, str)
            and re.fullmatch("[A-Za-z_][A-Za-z0-9_]*", key)
            and isinstance(value, str)
            and "$" not in value
            for key, value in env.items()
        ):
            raise ValueError("service environment values must be literal strings")
        result["services"][name] = {
            **spec,
            "user": "65534:65534",
            "read_only": True,
            "cap_drop": ["ALL"],
            "security_opt": ["no-new-privileges:true"],
            "mem_limit": "256m",
            "cpus": 0.5,
            "pids_limit": 128,
        }
    return result


def check_layout(root: Path) -> dict[str, Any]:
    """Require one explicit agent and check an ACP project with Harbor's own schema."""
    from harbor.models.agent.acp_source import AcpSourceManifest

    manifest = root / "harbor-agent.json"
    if manifest.is_file() == (root / "agent.json").is_file():
        raise ValueError("a Harbor package needs exactly one of harbor-agent.json and agent.json")
    compose = overlay(root)
    if not manifest.is_file():
        if not compose["services"]:
            raise ValueError("a packaged agent.json needs a Compose service")
        return compose
    if manifest.stat().st_size > 65536:
        raise ValueError("ACP manifest exceeds 64 KiB")
    acp = AcpSourceManifest.model_validate(strict_json_object(manifest.read_bytes()))
    project = root / acp.runtime.project
    if not all((project / name).is_file() for name in ("pyproject.toml", "uv.lock")):
        raise ValueError("the ACP project needs pyproject.toml and uv.lock")
    return compose
