"""Extract dataset archives without trusting their paths, links or metadata."""

import copy
import logging
import ntpath
import os
import shutil
import tarfile
import zipfile
from pathlib import PureWindowsPath

_LOG = logging.getLogger(__name__)
_TAR_FORMATS = {"tar", "gztar", "bztar", "xztar", "zstdtar"}


def _inside(root, path):
    resolved = os.path.realpath(path)
    if os.path.commonpath((root, resolved)) != root:
        raise shutil.ReadError(f"Archive path is outside the destination: {path!r}")
    return resolved


def _relative_path(name, *, link=False):
    parts = name.split("/")
    if not name or name.startswith("/") or (not link and ".." in parts):
        raise shutil.ReadError(f"Unsafe archive path: {name!r}")
    if os.name == "nt" and (
        "\\" in name
        or ntpath.splitdrive(name)[0]
        or any(
            part not in {"", ".", ".."}
            and (part.endswith((".", " ")) or ":" in part or PureWindowsPath(part).is_reserved())
            for part in parts
        )
    ):
        raise shutil.ReadError(f"Unsafe archive path: {name!r}")
    return name


class _DataTarFile(tarfile.TarFile):
    # Never turn a failed link into a copy of an unfiltered archive member (the
    # link emulation used by older Python versions). Hard links refer to files
    # that have already been extracted, as in archives produced by tar.
    def makelink(self, member, target):
        if member.issym():
            if os.path.lexists(target):
                os.unlink(target)
            os.symlink(member.linkname, target)
        else:
            os.link(os.path.realpath(member._link_target), target)

    def makelink_with_filter(self, member, target, filter_function, extraction_root):
        self.makelink(member, target)


def _destination(target_dir):
    target_dir = os.path.normpath(target_dir)
    if os.path.islink(target_dir):
        raise shutil.ReadError(f"Archive destination is a symbolic link: {target_dir!r}")
    return os.path.realpath(target_dir)


def _extract_tar(archive, target_dir, *, allow_links=True):
    root = _destination(target_dir)
    data_filter = getattr(tarfile, "data_filter", None)

    def checked(member, destination):
        try:
            return checked_member(member, destination)
        except (shutil.ReadError, OSError, ValueError) as error:
            _LOG.warning("Skipping tar member %r: %s", member.name, error)
            return None

    def checked_member(member, destination):
        path = os.path.join(destination, _relative_path(member.name.lstrip("/")))
        _inside(root, path)
        if member.name.startswith("/"):
            _LOG.warning("Extracting absolute tar member %r as a relative path", member.name)
            member = copy.copy(member)
            member.name = member.name.lstrip("/")
        if not (member.isreg() or member.isdir() or member.issym() or member.islnk()):
            raise shutil.ReadError(f"Unsupported archive member: {member.name!r}")
        if member.issym() or member.islnk():
            if not allow_links:
                raise shutil.ReadError(f"Links are not supported in this archive: {member.name!r}")
            name = _relative_path(member.linkname, link=True)
            parent = os.path.dirname(path) if member.issym() else root
            _inside(root, os.path.join(parent, name))
            normalized = os.path.normpath(name)
            link_target = _inside(root, os.path.join(parent, normalized))
            if member.islnk() and not os.path.isfile(link_target):
                raise shutil.ReadError(f"Hard link target is not an extracted file: {name!r}")
            if normalized != name:
                member = copy.copy(member)
                member.linkname = normalized
        if data_filter is not None:
            try:
                return data_filter(member, destination)
            except tarfile.FilterError as error:
                raise shutil.ReadError(str(error)) from error
        # Python builds before PEP 706 was backported still need per-member
        # validation and must not apply archive-controlled modes or ownership.
        member = copy.copy(member)
        member.uid = member.gid = -1
        member.uname = member.gname = ""
        member.mode = 0o755 if member.isdir() else 0o600 | (member.mode & 0o100)
        return member

    if data_filter is not None:
        tarfile.TarFile.extractall(archive, root, filter=checked)
    else:
        def safe_members():
            for member in archive:
                member = checked(member, root)
                if member is not None:
                    yield member

        tarfile.TarFile.extractall(archive, root, members=safe_members())


def extract_tar(archive_path, target_dir, *, fileobj=None, mode="r:*"):
    """Extract a tar from disk or a stream."""
    with _DataTarFile.open(name=archive_path, mode=mode, fileobj=fileobj) as archive:
        _extract_tar(archive, target_dir)


def extract_archive(archive_path, target_dir, *, format=None):
    """Extract supported ZIP and tar formats, skipping unsafe members."""
    archive_path = os.fspath(archive_path)
    if format is None:
        format = next(
            (name for name, extensions, _ in shutil.get_unpack_formats()
             if archive_path.lower().endswith(tuple(extensions))),
            None,
        )
    if format == "zip":
        root = _destination(target_dir)
        with zipfile.ZipFile(archive_path) as archive:
            for member in archive.infolist():
                try:
                    path = _relative_path(member.filename)
                    _inside(root, os.path.join(root, path))
                except (shutil.ReadError, OSError, ValueError) as error:
                    _LOG.warning("Skipping ZIP member %r: %s", member.filename, error)
                    continue
                archive.extract(member, root)
    elif format in _TAR_FORMATS:
        extract_tar(archive_path, target_dir)
    else:
        raise shutil.ReadError(f"Unsupported archive format: {archive_path!r}")

def guard_team_files_archives():
    """Apply the same data policy to folder downloads in the pinned SDK."""
    from types import SimpleNamespace

    from supervisely.api import file_api

    class TeamFilesTarFile(tarfile.TarFile):
        def extractall(self, path="."):
            with self:
                # The server's folder tar contains files and directories only.
                _extract_tar(self, path, allow_links=False)

    file_api.tarfile = SimpleNamespace(open=TeamFilesTarFile.open)
