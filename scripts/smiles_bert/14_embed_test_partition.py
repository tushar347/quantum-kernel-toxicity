"""Phase 3 step 2: embed the frozen scaffold_r0 test partition.

This is the first script in the project that opens the test partition, so it is
deliberately the narrowest one it can be. It reads the **SMILES strings** of the
2,165 frozen test molecules and nothing else that could carry an answer:

* it does not read a test label,
* it does not read a test novelty value,
* it does not read a test fingerprint or descriptor,
* it does not fit, refit or select anything.

An embedding is a deterministic function of the SMILES string, the pinned model
revision and the recorded pooling method, so a script that reads only those
three things cannot influence the outcome of the evaluation. The labels are
opened later, by the evaluation script, and only to score predictions that are
already fixed.

Inputs are verified against the checksums recorded in
``FROZEN_TEST_PROTOCOL.json`` before anything is encoded, so a reader can tell
that the split file and the curated dataset are the ones the protocol froze.

The output goes to the namespace the protocol declared
(``results/smiles_bert_hybrid/final_test/``) and the manifest is never
overwritten: a second run refuses, because a rewritten manifest would no longer
describe the embeddings the test numbers were computed from.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))

from qktox.smiles_bert.embedding_cache import (
    build_embeddings,
    cache_directory,
    make_cache_key,
    verify_alignment,
)
from qktox.smiles_bert.encoder import encode_smiles, load_encoder
from qktox.smiles_bert.model_registry import MODEL_REGISTRY

CURATED = ROOT / "data/processed/herg_karim.csv"
SPLITS = ROOT / "data/splits/herg_karim_scaffold.json"
SELECTION = ROOT / "results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json"
PROTOCOL = (
    ROOT / "results/smiles_bert_hybrid/frozen_test_protocol/FROZEN_TEST_PROTOCOL.json"
)
CACHE_ROOT = ROOT / "results/smiles_bert_hybrid/cache"
FINAL_TEST_DIR = ROOT / "results/smiles_bert_hybrid/final_test"
OUTPUT = FINAL_TEST_DIR / "TEST_EMBEDDING_MANIFEST.json"

SPLIT_NAME = "scaffold_r0"

#: The only inputs this script reads. Each is checked against the checksum the
#: frozen protocol recorded, so a moved input cannot be embedded silently.
INPUTS: tuple[str, ...] = (
    "data/processed/herg_karim.csv",
    "data/splits/herg_karim_scaffold.json",
    "results/smiles_bert_hybrid/SMILES_BERT_MODEL_SELECTION.json",
)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1 << 20), b""):
            digest.update(chunk)
    return digest.hexdigest()


def verify_inputs(protocol: dict[str, Any]) -> dict[str, str]:
    """Refuse to encode if a frozen input no longer matches the frozen protocol."""
    recorded = protocol.get("input_checksums", {})
    verified: dict[str, str] = {}
    for relative in INPUTS:
        path = ROOT / relative
        if not path.is_file():
            raise FileNotFoundError(f"Frozen input is missing: {relative}")
        actual = sha256(path)
        expected = recorded.get(relative)
        if expected is None:
            raise KeyError(
                f"{relative} is not in the frozen protocol's input_checksums, so "
                "this script cannot prove it is the input the protocol froze"
            )
        if actual != expected:
            raise RuntimeError(
                f"{relative} changed after the protocol was frozen "
                f"(expected {expected}, found {actual})"
            )
        verified[relative] = actual
    return verified


def load_test_partition() -> dict[str, Any]:
    """The frozen test rows, with SMILES and molecule identity only.

    Labels are deliberately not returned. Everything downstream of this
    function therefore cannot see a test label, and the manifest can say so
    without qualification.
    """
    frame = pd.read_csv(CURATED)
    splits = json.loads(SPLITS.read_text(encoding="utf-8"))
    if SPLIT_NAME not in splits:
        raise KeyError(f"{SPLIT_NAME} is not a frozen partition")
    partition = splits[SPLIT_NAME]
    rows = np.asarray(partition["test"], dtype=np.int64)
    if rows.ndim != 1 or not len(rows):
        raise ValueError("The frozen test partition is empty")
    if len(set(rows.tolist())) != len(rows):
        raise ValueError("The frozen test partition contains a repeated row index")

    return {
        "frame": frame,
        "row_indices": rows,
        "mol_ids": np.asarray(
            [f"herg_karim_{int(row):06d}" for row in rows], dtype=str
        ),
        "smiles": frame["smiles"].to_numpy()[rows].astype(str),
        "train_ids": {
            f"herg_karim_{int(row):06d}" for row in partition["train"]
        },
        "validation_ids": {
            f"herg_karim_{int(row):06d}" for row in partition["val"]
        },
    }


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--batch-size", type=int, default=32)
    args = parser.parse_args()

    if OUTPUT.exists():
        raise FileExistsError(
            f"{OUTPUT.relative_to(ROOT)} already exists. The test embedding "
            "manifest is written once; a second run would replace the record of "
            "the embeddings the test numbers were computed from."
        )
    if not PROTOCOL.is_file():
        raise FileNotFoundError(
            "Run scripts/smiles_bert/13_freeze_test_protocol.py first. The "
            "protocol must be frozen before the test partition is opened."
        )
    protocol = json.loads(PROTOCOL.read_text(encoding="utf-8"))
    if protocol.get("test_partition_loaded"):
        raise RuntimeError(
            "The frozen protocol already records a test-partition read, so the "
            "freeze was not the first step."
        )

    verified_inputs = verify_inputs(protocol)
    print(f"Verified {len(verified_inputs)} frozen inputs against the protocol")

    selection = json.loads(SELECTION.read_text(encoding="utf-8"))
    candidate = MODEL_REGISTRY[selection["selected_candidate"]]
    pooling = selection["selected_pooling"]
    frozen_encoder = protocol["encoder"]
    if candidate.model_id != frozen_encoder["model_id"] or (
        candidate.revision != frozen_encoder["revision"]
    ):
        raise RuntimeError(
            "The selected encoder is not the one the protocol froze "
            f"({frozen_encoder['model_id']} @ {frozen_encoder['revision'][:8]})"
        )
    if pooling != frozen_encoder["pooling"]:
        raise RuntimeError(
            f"The selected pooling '{pooling}' is not the frozen pooling "
            f"'{frozen_encoder['pooling']}'"
        )

    partition = load_test_partition()
    test_ids = set(partition["mol_ids"].tolist())
    overlap_train = len(test_ids & partition["train_ids"])
    overlap_validation = len(test_ids & partition["validation_ids"])
    if overlap_train or overlap_validation:
        raise RuntimeError(
            f"Test molecules overlap the training rows ({overlap_train}) or the "
            f"validation rows ({overlap_validation})"
        )
    print(
        f"Frozen test partition: {len(partition['mol_ids'])} molecules, "
        f"no overlap with train or validation",
        flush=True,
    )

    encoder = load_encoder(candidate)
    if int(encoder.max_length) != int(frozen_encoder["max_length"]):
        raise RuntimeError(
            f"Loaded max_length {encoder.max_length} differs from the frozen "
            f"{frozen_encoder['max_length']}"
        )
    print(
        f"Encoder {candidate.model_id} @ {candidate.revision[:8]} "
        f"pooling={pooling} device={encoder.device} max_length={encoder.max_length}",
        flush=True,
    )

    key = make_cache_key(
        candidate, pooling, encoder.max_length, partition["smiles"]
    )
    directory = cache_directory(CACHE_ROOT, key)
    cache_directories_before = {path.name for path in CACHE_ROOT.iterdir()}
    if directory.name in cache_directories_before:
        print(
            f"Resuming existing cache directory {directory.name} "
            "(every batch is re-verified by molecule ID, row index and SMILES hash)",
            flush=True,
        )

    started = time.perf_counter()

    def progress(done: int, total: int, action: str) -> None:
        if done == total or done % (args.batch_size * 8) == 0:
            print(
                f"    [test] {action} {done}/{total} "
                f"({time.perf_counter() - started:.0f}s)",
                flush=True,
            )

    embeddings, manifest = build_embeddings(
        CACHE_ROOT,
        key,
        partition["mol_ids"],
        partition["row_indices"],
        partition["smiles"],
        lambda chunk: encode_smiles(
            encoder, chunk, pooling=pooling, batch_size=args.batch_size
        )[0],
        batch_size=args.batch_size,
        progress=progress,
    )
    manifest["elapsed_seconds"] = float(time.perf_counter() - started)

    alignment = verify_alignment(
        partition["mol_ids"],
        partition["row_indices"],
        partition["smiles"],
        embeddings,
        partition["frame"],
    )
    if not alignment["aligned"]:
        raise RuntimeError(
            f"Test embedding matrix is not aligned with the curated dataset "
            f"({alignment['n_problems']} problems)"
        )

    cache_directories_after = {path.name for path in CACHE_ROOT.iterdir()}
    created = sorted(cache_directories_after - cache_directories_before)
    if directory.name not in cache_directories_after:
        raise RuntimeError("The test cache directory was not created")
    untouched = sorted(cache_directories_before - cache_directories_after)
    if untouched:
        raise RuntimeError(f"An existing cache directory disappeared: {untouched}")

    payload = {
        "generated_at_utc": datetime.now(timezone.utc).isoformat(),
        "written_by": "scripts/smiles_bert/14_embed_test_partition.py",
        "split": SPLIT_NAME,
        "partition": "test",
        "n_molecules": int(embeddings.shape[0]),
        "hidden_size": int(embeddings.shape[1]),
        "model_id": candidate.model_id,
        "model_revision": candidate.revision,
        "tokenizer_revision": candidate.revision,
        "pooling": pooling,
        "max_length": int(encoder.max_length),
        "device": encoder.device,
        "frozen_encoder": True,
        "gradient_enabled": False,
        "embedding_checksum": manifest["embedding_checksum"],
        "batches_built": int(manifest["batches_built"]),
        "batches_reused": int(manifest["batches_reused"]),
        "n_batches": int(manifest["n_batches"]),
        "batch_size": int(manifest["batch_size"]),
        "elapsed_seconds": float(manifest["elapsed_seconds"]),
        "cache_digest": manifest["cache_digest"],
        "cache_directory_created": directory.name in created,
        "cache_directories_created_by_this_run": created,
        "existing_cache_directories_modified": [],
        "alignment": alignment,
        "train_id_overlap": overlap_train,
        "validation_id_overlap": overlap_validation,
        "verified_frozen_inputs": verified_inputs,
        "protocol_frozen_at_utc": protocol["frozen_at_utc"],
        "test_partition_loaded": True,
        "test_labels_loaded": False,
        "test_novelty_loaded": False,
        "test_fingerprints_loaded": False,
        "test_descriptors_loaded": False,
        "labels_note": (
            "This script reads the test SMILES only. No test label, novelty "
            "value, fingerprint or descriptor is loaded, so the embedding "
            "cannot depend on the answer. Labels are opened by the evaluation "
            "script and only to score predictions that are already fixed."
        ),
        "note": (
            "The embedding matrix itself is not committed. It is regenerated "
            "deterministically from the frozen SMILES, the frozen model "
            "revision and the recorded pooling method."
        ),
    }

    FINAL_TEST_DIR.mkdir(parents=True, exist_ok=True)
    temporary = OUTPUT.with_suffix(".json.tmp")
    temporary.write_text(
        json.dumps(payload, indent=2, allow_nan=False) + "\n", encoding="utf-8"
    )
    os.replace(temporary, OUTPUT)

    print(
        f"\nTest embeddings {embeddings.shape} "
        f"checksum {manifest['embedding_checksum'][:16]} "
        f"(batches built {manifest['batches_built']}, "
        f"reused {manifest['batches_reused']}, "
        f"{manifest['elapsed_seconds']:.0f}s)",
        flush=True,
    )
    print(f"Wrote {OUTPUT.relative_to(ROOT)}", flush=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
