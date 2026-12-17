# Changelog

## 1.1.0-rc.2 (candidate)

- Accept independent digest files through `--capture-pins` during offline
  package verification. Reject in-package pins and malformed digests.

## 1.1.0-rc.1 (candidate)

- Add whole-group scene reviews and read-only verification of acquisition packages.
- Bind optional public capture sources to independent SHA-256 pins.
- Separate low texture from lower-field blur warnings and retain v1 review replay.

## 1.0.0

- Adopt the numbered download and sequence pipelines and resumable grid search.
- Add atomic storage, sequence recovery, offline audits and a read-only viewer.
- Include the bounded POSIX acquisition launcher and reproducible release builder.
- Replace the machine-specific image root with `images/`. Set
  `PANOCRAWLER_IMAGES_ROOT` to reuse an existing dataset.
