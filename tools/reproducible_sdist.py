# SPDX-FileCopyrightText: 2026 Debmalya Ray
# SPDX-License-Identifier: MIT

"""Normalize a local experimental source distribution."""

import argparse
import copy
import gzip
import hashlib
import pathlib
import tarfile


def inventory(path):
    result = {}

    with tarfile.open(path, "r:gz") as archive:
        for item in archive.getmembers():

            if item.name in result:
                raise ValueError("Duplicate archive member")

            name = pathlib.PurePosixPath(item.name)

            if name.is_absolute() or ".." in name.parts:
                raise ValueError("Unsafe archive member")

            if not (item.isfile() or item.isdir()):
                raise ValueError("Unsupported archive member")

            content = (
                archive.extractfile(item).read()
                if item.isfile() else b""
            )

            result[item.name] = (
                item.type,
                item.mode,
                item.size,
                hashlib.sha256(content).hexdigest(),
            )

    return result


def normalize(source, destination, epoch):

    source = pathlib.Path(source)
    destination = pathlib.Path(destination)

    if source.resolve() == destination.resolve():
        raise ValueError("Refusing in-place normalization")

    if destination.exists():
        raise FileExistsError(destination)

    expected = inventory(source)

    with tarfile.open(source, "r:gz") as original:
        with destination.open("xb") as raw:
            with gzip.GzipFile(
                filename="",
                fileobj=raw,
                mode="wb",
                mtime=epoch,
                compresslevel=9,
            ) as compressed:
                with tarfile.open(
                    fileobj=compressed,
                    mode="w",
                    format=tarfile.PAX_FORMAT,
                ) as target:

                    for member in sorted(
                        original.getmembers(),
                        key=lambda item: item.name,
                    ):

                        item = copy.copy(member)
                        item.mtime = epoch

                        item.pax_headers = {
                            key: value
                            for key, value
                            in member.pax_headers.items()
                            if key not in {
                                "mtime", "atime", "ctime"
                            }
                        }

                        target.addfile(
                            item,
                            original.extractfile(member)
                            if member.isfile() else None,
                        )

    if inventory(destination) != expected:
        raise RuntimeError("Archive payload changed")

    print(hashlib.sha256(
        destination.read_bytes()
    ).hexdigest())


if __name__ == "__main__":

    parser = argparse.ArgumentParser()

    parser.add_argument("source")
    parser.add_argument("destination")
    parser.add_argument("--epoch", required=True, type=int)

    args = parser.parse_args()

    normalize(
        args.source,
        args.destination,
        args.epoch,
    )
