# SPDX-FileCopyrightText: Copyright 2026, Arm Limited and/or its affiliates.
# SPDX-License-Identifier: Apache-2.0
"""Hatchling hooks used to customize package metadata and wheel tags."""

from __future__ import annotations

import hashlib
import io
import json
import os
import re
import runpy
import subprocess
from email import message_from_bytes
from importlib.metadata import distribution
from pathlib import Path
from string import Template
from tempfile import TemporaryDirectory
from typing import Any, cast
from zipfile import ZipFile

from cyclonedx.contrib.license.factories import LicenseFactory
from cyclonedx.model import ExternalReference, ExternalReferenceType, XsUri
from cyclonedx.model.bom import Bom, BomMetaData
from cyclonedx.model.component import Component, ComponentType
from cyclonedx.model.license import LicenseExpression
from cyclonedx.output import make_outputter
from cyclonedx.schema import OutputFormat, SchemaVersion
from hatchling.builders.hooks.plugin.interface import BuildHookInterface
from hatchling.metadata.plugin.interface import MetadataHookInterface
from packageurl import PackageURL


def _replace_markdown_relative_paths(path: Path, file_name: str, revision: str) -> str:
    """Replace relative paths in md file with links to GitHub."""
    md_url = Template("https://github.com/arm/mlia-ethos-u/blob/$rev/$link")
    img_url = Template("https://raw.githubusercontent.com/arm/mlia-ethos-u/$rev/$link")
    md_link_pattern = r"(!?\[.+?\]\((.+?)\))"

    content = path.joinpath(file_name).read_text(encoding="utf-8")
    for match, link in re.findall(md_link_pattern, content):
        link_path = link.split("#", 1)[0]
        if link.startswith("#") or path.joinpath(link_path).exists():
            if link.startswith("#"):
                new_url = md_url.substitute(rev=revision, link=file_name + link)
            else:
                template = img_url if match[0] == "!" else md_url
                new_url = template.substitute(rev=revision, link=link)
            target = f"({link})"
            md_link = match.replace(target, f"({new_url})", 1)
            content = content.replace(match, md_link)
    return content


def _get_revision(root: Path, fallback: str) -> str:
    """Return the current commit hash, or fallback when Git is unavailable."""
    try:
        worktree = subprocess.run(
            ["git", "rev-parse", "--show-toplevel"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )

        # The source package placed inside a git repo,
        # but not a git repo itself
        if Path(worktree.stdout.strip()).resolve() != root.resolve():
            return fallback

        revision = subprocess.run(
            ["git", "rev-parse", "HEAD"],
            cwd=root,
            check=True,
            capture_output=True,
            text=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return fallback

    return revision.stdout.strip() or fallback


def _get_revision_fallback(version: str) -> str:
    """Extract the commit hash from a development version when available."""
    match = re.fullmatch(r"\d+\.\d+\.\d+\.dev\d+\+([A-Za-z0-9]+)", version)
    return match.group(1) if match else f"v{version}"


class WheelBuildHook(BuildHookInterface):
    """Set python tag to py312."""

    def initialize(self, version: str, build_data: dict) -> None:
        """Set python tag to py312."""
        build_data["tag"] = "py312-none-any"


class MetadataHook(MetadataHookInterface):
    """Rewrite README links in package metadata."""

    def update(self, metadata: dict) -> None:
        """Mutate Hatch metadata with rewritten README content."""
        root = Path(self.root)
        version = str(metadata.get("version", ""))
        revision = _get_revision(root, _get_revision_fallback(version))
        pypi_md = _replace_markdown_relative_paths(root, "README.md", revision)
        if os.getenv("MLIA_DEBUG"):
            (root / "PYPI.md").write_text(pypi_md)
        metadata["readme"] = {"content-type": "text/markdown", "text": pypi_md}


def _external_reference_type(label: str) -> ExternalReferenceType:
    """Map common project URL labels to CycloneDX reference types."""
    normalized_label = re.sub(r"[^a-z]", "", label.casefold())
    return {
        "documentation": ExternalReferenceType.DOCUMENTATION,
        "homepage": ExternalReferenceType.WEBSITE,
        "issues": ExternalReferenceType.ISSUE_TRACKER,
        "issuetracker": ExternalReferenceType.ISSUE_TRACKER,
        "repository": ExternalReferenceType.SCM,
        "source": ExternalReferenceType.SCM,
    }.get(normalized_label, ExternalReferenceType.OTHER)


def create_sbom(
    *,
    name: str,
    normalized_name: str,
    version: str,
    description: str,
    license_expression: str,
    urls: dict[str, str],
) -> dict[str, Any]:
    """Create a CycloneDX SBOM describing the software contained in the wheel."""
    purl = PackageURL(type="pypi", name=normalized_name, version=version)
    component = Component(
        type=ComponentType.LIBRARY,
        name=name,
        version=version,
        bom_ref=str(purl),
        purl=purl,
        description=description or None,
        licenses=(
            [LicenseFactory().make_from_string(license_expression)]
            if license_expression
            else None
        ),
        external_references=[
            ExternalReference(
                type=_external_reference_type(label),
                url=XsUri(url),
                comment=label,
            )
            for label, url in urls.items()
        ],
    )
    bom = Bom(
        metadata=BomMetaData(
            component=component,
        )
    )

    # The wheel version and contents determine this SBOM, so omit generated
    # identifiers and timestamps to keep identical local builds reproducible.
    cast(Any, bom).serial_number = None
    cast(Any, bom.metadata).timestamp = None

    outputter = make_outputter(
        bom=bom,
        output_format=OutputFormat.JSON,
        schema_version=SchemaVersion.V1_6,
    )
    return cast(dict[str, Any], json.loads(outputter.output_as_string()))


def _sbom_component(
    name: str, version: str | None, license_name: str = "", ecosystem: str = "generic"
) -> dict:
    """Describe a bundled package using its declared identity and license."""
    component: dict[str, Any] = {"type": "library", "name": name}
    if version:
        component["version"] = version
        namespace, package = (
            name.split("/", 1)
            if ecosystem == "npm" and name.startswith("@")
            else (None, name)
        )
        component["purl"] = str(
            PackageURL(
                type=ecosystem, namespace=namespace, name=package, version=version
            )
        )
    if license_name:
        license_value = LicenseFactory().make_from_string(license_name)
        if isinstance(license_value, LicenseExpression):
            expression = re.sub(
                r"\b(and|or|with)\b",
                lambda match: match[0].upper(),
                license_value.value,
                flags=re.IGNORECASE,
            )
            component["licenses"] = [{"expression": expression}]
        else:
            component["licenses"] = [
                {
                    "license": (
                        {"id": license_value.id}
                        if license_value.id
                        else {"name": license_value.name}
                    )
                }
            ]
    return component


def _sbom_wheel(wheel: ZipFile, location: str, components: list[dict]) -> None:
    """Read bundled wheel metadata, embedded SBOMs, and copied core sources."""
    members = wheel.namelist()
    metadata = message_from_bytes(
        wheel.read(next(p for p in members if p.endswith(".dist-info/METADATA")))
    )
    name, version = metadata["Name"], metadata["Version"]
    if not name or not version:
        raise ValueError(f"Missing package identity in {location}")
    package = _sbom_component(
        name,
        version,
        metadata.get("License-Expression") or metadata.get("License") or "",
        "pypi",
    )
    package["properties"] = [{"name": "mlia:wheel-path", "value": location}]
    components.append(package)
    core = distribution("mlia")
    for item in core.files or []:
        if (
            str(item).endswith(".py")
            and str(item) in members
            and wheel.read(str(item)) == Path(str(core.locate_file(item))).read_bytes()
        ):
            components.append(
                _sbom_component(
                    "mlia",
                    core.version,
                    core.metadata["License-Expression"] or "Apache-2.0",
                    "pypi",
                )
            )
            break
    for member in sorted(members):
        if member.endswith(".whl"):
            with ZipFile(io.BytesIO(wheel.read(member))) as nested:
                _sbom_wheel(nested, location + "!/" + member, components)
        elif "/sboms/" in member and member.endswith(".cdx.json"):
            document = json.loads(wheel.read(member))
            for child in document.get("components", []):
                if (
                    child["name"].replace("_", "-").lower()
                    != name.replace("_", "-").lower()
                ):
                    components.append(child)
        elif member.endswith(("third_party_licenses.txt", "/NOTICE.txt")):
            _sbom_notices(
                wheel.read(member).decode("utf-8"), location + "!/" + member, components
            )
        elif member.startswith(
            "mlia/resources/backends/applications/inference_runner-sse-"
        ) and member.endswith(".axf"):
            components.append(_sbom_inference_runner(wheel, member, location))
    _sbom_python_vendors(wheel, components)


def _sbom_inference_runner(wheel: ZipFile, member: str, location: str) -> dict:
    """Describe a shipped runner binary using its release path and licence sidecar."""
    directory = Path(member).parent.name
    release = re.fullmatch(
        r"(inference_runner-sse-\d+)-(\d+\.\d+\.\d+)-(.+)", directory
    )
    if release is None:
        raise ValueError(f"Unknown inference runner release: {member}")
    sidecar = member + ".license"
    text = wheel.read(sidecar).decode("utf-8")
    licenses = re.findall(r"^SPDX-License-Identifier:\s*(.+)$", text, re.MULTILINE)
    if len(licenses) != 1:
        raise ValueError(f"Expected one SPDX licence declaration in {sidecar}")
    component = _sbom_component(f"{release[1]}-{release[3]}", release[2], licenses[0])
    component["type"] = "application"
    digest = hashlib.sha256()
    with wheel.open(member) as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    component["hashes"] = [{"alg": "SHA-256", "content": digest.hexdigest()}]
    copyrights = re.findall(r"^SPDX-FileCopyrightText:\s*(.+)$", text, re.MULTILINE)
    if copyrights:
        component["copyright"] = "\n".join(copyrights)
    component["properties"] = [
        {"name": "mlia:wheel-path", "value": location + "!/" + member},
        {"name": "mlia:inventory-source", "value": location + "!/" + sidecar},
    ]
    return component


def _sbom_notices(text: str, source: str, components: list[dict]) -> None:
    """Read component declarations shipped in Arm vendor notices."""
    if "SECTION 1: THIRD PARTY SOFTWARE PROJECTS" in text:
        section = text.split("SECTION 1: THIRD PARTY SOFTWARE PROJECTS", 1)[1].split(
            "SECTION 2", 1
        )[0]
        for entry in re.split(r"^Name:\s*", section, flags=re.MULTILINE)[1:]:
            title = entry.splitlines()[0].strip()
            if any(
                marker in title
                for marker in (
                    "Video Processor Fast Models only",
                    "Windows OS only",
                    ".dll",
                )
            ):
                continue
            match = re.match(
                r"(.+?)[, ]+v?(\d+\.\d+[0-9A-Za-z.+_-]*|[0-9a-f]{40})\b", title
            )
            name, version = (match[1].strip(", "), match[2]) if match else (title, None)
            license_match = re.search(
                r"License\(s\):\s*(.*?)(?=^Copyright\(s\):|^Source\(s\):|\Z)",
                entry,
                re.MULTILINE | re.DOTALL,
            )
            license_name = (
                " ".join(license_match[1].split()).split("See later")[0].strip()
                if license_match
                else ""
            )
            component = _sbom_component(name, version, license_name)
            component["properties"] = [
                {"name": "mlia:inventory-source", "value": source}
            ]
            components.append(component)
    elif "Third-party components and their licenses:" in text:
        for entry in re.split(r"^Component:\s*", text, flags=re.MULTILINE)[1:]:
            title = entry.splitlines()[0].strip()
            match = re.match(r"(.+?), v(\S+)", title)
            name, version = (match[1], match[2]) if match else (title, None)
            license_match = re.search(r"^License:\s*(.+)$", entry, re.MULTILINE)
            component = _sbom_component(
                name, version, license_match[1] if license_match else ""
            )
            component["properties"] = [
                {"name": "mlia:inventory-source", "value": source}
            ]
            components.append(component)


def _sbom_python_vendors(wheel: ZipFile, components: list[dict]) -> None:
    """Read Python vendoring manifests and version literals without executing code."""
    declared = set()
    packages: dict[str, dict[str, Any]] = {}
    for path in sorted(wheel.namelist()):
        if path.endswith("/_vendor/vendor.txt"):
            for name, version in re.findall(
                r"^\s*([A-Za-z0-9_.-]+)==([^\s;]+)",
                wheel.read(path).decode(),
                re.MULTILINE,
            ):
                declared.add(name.lower().replace("-", "_"))
                components.append(_sbom_component(name, version, ecosystem="pypi"))
        elif "/_vendor/" in path and path.endswith(".py"):
            name = path.split("/_vendor/", 1)[1].split("/", 1)[0].removesuffix(".py")
            if name.startswith("_"):
                continue
            package = packages.setdefault(
                name, _sbom_component(name.replace("_", "-"), None)
            )
            text = wheel.read(path).decode("utf-8")
            match = re.search(
                r"^__version__\s*=\s*['\"]([^'\"]+)['\"]\s*(?:#.*)?$",
                text,
                re.MULTILINE,
            )
            if match:
                package.update(
                    _sbom_component(name.replace("_", "-"), match[1], ecosystem="pypi")
                )
    components.extend(
        package for name, package in packages.items() if name.lower() not in declared
    )


def _stage_package_sbom(hook: Any, build_data: dict, **extra: Any) -> None:
    """Generate the wheel SBOM once, preserving it in source distributions."""
    root = Path(hook.root)
    prepared = root / "sbom.cdx.json"
    project = hook.metadata.core
    document = create_sbom(
        name=project.raw_name,
        normalized_name=project.name,
        version=hook.metadata.version,
        description=project.description,
        license_expression=project.license_expression,
        urls=project.urls,
        **extra,
    )
    if (root / "PKG-INFO").is_file():
        saved = json.loads(prepared.read_text(encoding="utf-8"))
        if saved["metadata"]["component"]["version"] != hook.metadata.version:
            raise ValueError("Prepared SBOM version differs from package version")
        document = saved
    else:
        components = document.get("components", [])
        for source, target in build_data.get("force_include", {}).items():
            if str(source).endswith(".whl"):
                path = root / source
                before = len(components)
                with ZipFile(path) as wheel:
                    _sbom_wheel(wheel, str(target).removeprefix("src/"), components)
                with path.open("rb") as stream:
                    components[before]["hashes"] = [
                        {
                            "alg": "SHA-256",
                            "content": hashlib.file_digest(
                                stream, "sha256"
                            ).hexdigest(),
                        }
                    ]
        document["components"] = components
    components = document.get("components", [])
    unique: dict[tuple[str, str | None, str], dict[str, Any]] = {}
    for component in components:
        key = (
            component["name"].lower().replace("_", "-"),
            component.get("version"),
            json.dumps(component.get("hashes", []), sort_keys=True),
        )
        if key in unique:
            for prop in component.get("properties", []):
                if prop not in unique[key].setdefault("properties", []):
                    unique[key]["properties"].append(prop)
            continue
        component["bom-ref"] = (
            "component:" + hashlib.sha256(repr(key).encode()).hexdigest()
        )
        unique[key] = component
    document["components"] = list(unique.values())
    document["dependencies"] = [
        {
            "ref": document["metadata"]["component"]["bom-ref"],
            "dependsOn": [c["bom-ref"] for c in unique.values()],
        }
    ]
    document["compositions"] = [
        {
            "aggregate": "incomplete",
            "assemblies": [document["metadata"]["component"]["bom-ref"]],
        }
    ]
    hook._sbom_directory = TemporaryDirectory(prefix="mlia-sbom-")
    path = Path(hook._sbom_directory.name) / f"{hook.metadata.core.name}.cdx.json"
    path.write_text(json.dumps(document, indent=2) + "\n", encoding="utf-8")
    if hook.target_name == "wheel":
        build_data.setdefault("sbom_files", []).append(str(path))
    else:
        build_data.setdefault("force_include", {})[str(path)] = "sbom.cdx.json"


class CustomBuildHook(BuildHookInterface):
    """Prepare runtime resources and include the package SBOM."""

    _sbom_directory: TemporaryDirectory[str]

    def initialize(self, version: str, build_data: dict) -> None:
        """Run existing runtime preparation before describing the wheel contents."""
        runtime_hook = runpy.run_path(
            str(Path(self.root) / "runtime/hatch_runtime.py")
        )["RuntimeBuildHook"]
        runtime_hook.initialize(self, version, build_data)
        _stage_package_sbom(self, build_data)

    def finalize(self, version: str, build_data: dict, artifact_path: str) -> None:
        """Remove the temporary SBOM after packaging."""
        self._sbom_directory.cleanup()


def get_build_hook() -> type[CustomBuildHook]:
    """Select the runtime and SBOM hook alongside the existing wheel-tag helper."""
    return CustomBuildHook
