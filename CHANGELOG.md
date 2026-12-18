# Changelog

## 1.3.0

- Build a local scene catalog from pinned inputs and versioned reviews.
- Query by purpose, stratum, spacing and point count. Read selected PNGs by
  verified reference and protect reserved and previously used images across packages.

## 1.2.0

- Screen entire sequences for blur boundaries before selection and training export.
- Evaluate coverage and held-out references on continuous segments.

## 1.1.0

- Package ordered observations with public source evidence and verify capture pins offline.
- Keep missing or conflicting evidence visible during review.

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
