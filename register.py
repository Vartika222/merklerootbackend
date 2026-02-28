"""
register.py
─────────────────────────────────────────────────────────────────────────────
One-time registration script. Run this ONCE after:
  1. build_cluster.py has been run (centroid.pkl exists)
  2. BioLedger contracts are deployed
  3. .env is filled in

This script:
  1. Hashes all images in dataset/authorized/ → builds Merkle root → registers DatasetVersion
  2. Hashes centroid.pkl → registers ModelVersion linked to that dataset
  3. Saves both hashes to registered_hashes.json for use by app.py at runtime

Run:
  python register.py

You only need to re-run this if:
  - You retrain the model (new centroid.pkl)
  - You update the dataset (new authorized images)
"""

import os
import json
import hashlib
import pickle
import logging
from pathlib import Path

from web3 import Web3
from dotenv import load_dotenv
from blockchain import (
    get_client,
    keccak256_file,
    keccak256_bytes,
    bytes32_to_hex,
)

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

AUTHORIZED_DIR     = "dataset/authorized"
CENTROID_PATH      = "centroid.pkl"
HASHES_OUTPUT_PATH = "registered_hashes.json"


# ── Step 1: Build dataset Merkle root ────────────────────────────────────────

def build_dataset_hash(authorized_dir: str) -> bytes:
    """
    Hash every image in authorized_dir using keccak256.
    Sort filenames for determinism.
    Build a simple binary Merkle tree over the leaf hashes.
    Returns the 32-byte Merkle root.
    """
    image_extensions = {".jpg", ".jpeg", ".png", ".bmp"}
    files = sorted([
        os.path.join(authorized_dir, f)
        for f in os.listdir(authorized_dir)
        if Path(f).suffix.lower() in image_extensions
    ])

    if not files:
        raise ValueError(f"register: No images found in {authorized_dir}")

    logger.info(f"  Hashing {len(files)} dataset images...")

    leaves = [keccak256_file(fp) for fp in files]

    for fp, leaf in zip(files, leaves):
        logger.info(f"    {os.path.basename(fp)} → {bytes32_to_hex(leaf)[:18]}...")

    # Build Merkle tree
    layer = leaves
    while len(layer) > 1:
        next_layer = []
        for i in range(0, len(layer), 2):
            left  = layer[i]
            right = layer[i + 1] if i + 1 < len(layer) else layer[i]

            # Deterministic ordering
            if left.hex() <= right.hex():
                combined = left + right
            else:
                combined = right + left

            next_layer.append(Web3.keccak(combined))
        layer = next_layer

    root = layer[0]
    logger.info(f"  Dataset Merkle root: {bytes32_to_hex(root)}")
    return root


# ── Step 2: Hash the model artifact ──────────────────────────────────────────

def build_model_hash(centroid_path: str) -> bytes:
    """
    Hash centroid.pkl (the model artifact) using keccak256.
    The file must be the exact bytes used at inference time.
    """
    if not os.path.exists(centroid_path):
        raise FileNotFoundError(
            f"register: {centroid_path} not found. Run build_cluster.py first."
        )

    model_hash = keccak256_file(centroid_path)
    logger.info(f"  Model hash (centroid.pkl): {bytes32_to_hex(model_hash)}")
    return model_hash


# ── Main ──────────────────────────────────────────────────────────────────────

def main():
    logger.info("=" * 55)
    logger.info("  BioLedger Registration")
    logger.info("=" * 55)

    client = get_client()
    logger.info(f"  Connected wallet: {client.address}")

    # Step 1: Dataset
    logger.info("\n[1/2] Registering dataset...")
    dataset_hash = build_dataset_hash(AUTHORIZED_DIR)
    dataset_result = client.register_dataset(dataset_hash, metadata_uri="")
    logger.info(f"  Status : {dataset_result['status']}")
    if "tx_hash" in dataset_result:
        logger.info(f"  Tx     : {dataset_result['tx_hash']}")
        logger.info(f"  Block  : {dataset_result['block_number']}")

    # Step 2: Model
    logger.info("\n[2/2] Registering model...")
    model_hash = build_model_hash(CENTROID_PATH)
    model_result = client.register_model(
        model_hash,
        dataset_hash,
        metadata_uri=""
    )
    logger.info(f"  Status : {model_result['status']}")
    if "tx_hash" in model_result:
        logger.info(f"  Tx     : {model_result['tx_hash']}")
        logger.info(f"  Block  : {model_result['block_number']}")

    # Step 3: Save hashes for app.py to load at runtime
    output = {
        "dataset_hash": bytes32_to_hex(dataset_hash),
        "model_hash":   bytes32_to_hex(model_hash),
        "dataset_status": dataset_result["status"],
        "model_status":   model_result["status"],
    }

    with open(HASHES_OUTPUT_PATH, "w") as f:
        json.dump(output, f, indent=2)

    logger.info(f"\n  Saved → {HASHES_OUTPUT_PATH}")
    logger.info("\n" + "=" * 55)
    logger.info("  Registration complete.")
    logger.info("  You can now run app.py")
    logger.info("=" * 55)

    return output


if __name__ == "__main__":
    main()