"""
app.py  —  UPDATED VERSION
─────────────────────────────────────────────────────────────────────────────
Changes from original:
  1. Hash uses keccak256 (not SHA-256) to match Solidity bytes32
  2. output_hash computed from inference result dict
  3. model_hash loaded from registered_hashes.json (written by register.py)
  4. blockchain.log_inference() called after every analysis
  5. inference_id + tx_hash + polygonscan_url returned in response
  6. Blockchain errors are non-fatal — AI result still returned with error flag
─────────────────────────────────────────────────────────────────────────────
"""

import os
import json
import logging

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "3"

from flask import Flask, request, jsonify
from flask_cors import CORS

from ai_module import analyze_image
from blockchain import get_client, keccak256_file, keccak256_dict, bytes32_to_hex
from dotenv import load_dotenv

load_dotenv()
logging.basicConfig(level=logging.INFO, format="%(levelname)s  %(message)s")
logger = logging.getLogger(__name__)

app = Flask(__name__)
CORS(app)

UPLOAD_FOLDER      = "uploads"
HASHES_PATH        = "registered_hashes.json"
POLYGONSCAN_BASE   = os.getenv(
    "POLYGONSCAN_BASE_URL",
    "https://amoy.polygonscan.com/tx"   # default: Polygon Amoy testnet
)

os.makedirs(UPLOAD_FOLDER, exist_ok=True)


# ── Load registered hashes at startup ────────────────────────────────────────

def load_registered_hashes() -> dict:
    """
    Load model_hash and dataset_hash written by register.py.
    These are the on-chain registered hashes this backend will reference
    in every logInference() call.
    """
    if not os.path.exists(HASHES_PATH):
        raise FileNotFoundError(
            f"app: {HASHES_PATH} not found. Run register.py before starting app.py."
        )
    with open(HASHES_PATH) as f:
        return json.load(f)


try:
    _registered = load_registered_hashes()
    MODEL_HASH_HEX   = _registered["model_hash"]
    DATASET_HASH_HEX = _registered["dataset_hash"]

    # Convert hex strings back to raw bytes for Web3 contract calls
    MODEL_HASH_BYTES   = bytes.fromhex(MODEL_HASH_HEX.replace("0x", ""))
    DATASET_HASH_BYTES = bytes.fromhex(DATASET_HASH_HEX.replace("0x", ""))

    logger.info(f"Loaded model hash  : {MODEL_HASH_HEX}")
    logger.info(f"Loaded dataset hash: {DATASET_HASH_HEX}")
except FileNotFoundError as e:
    logger.error(str(e))
    MODEL_HASH_BYTES   = None
    DATASET_HASH_BYTES = None


# ── Routes ────────────────────────────────────────────────────────────────────

@app.route("/analyze", methods=["POST"])
def analyze():
    if "image" not in request.files:
        return jsonify({"error": "No image uploaded"}), 400

    file     = request.files["image"]
    filepath = os.path.join(UPLOAD_FOLDER, file.filename)
    file.save(filepath)

    # ── 1. Run AI inference ───────────────────────────────────────────────────
    result = analyze_image(filepath)

    # ── 2. Compute keccak256 hashes (bytes32-compatible) ─────────────────────

    # inputHash  = keccak256 of the raw image bytes
    input_hash_bytes = keccak256_file(filepath)

    # outputHash = keccak256 of canonical JSON of the inference result
    # Keys sorted, floats rounded — fully deterministic
    output_payload = {
        "trust_score":      result["trust_score"],
        "anomaly":          result["anomaly"],
        "cosine_distance":  result["cosine_distance"],
        "status":           result["status"],
    }
    output_hash_bytes = keccak256_dict(output_payload)

    # ── 3. Log inference on-chain ─────────────────────────────────────────────
    chain_result = {}
    chain_error  = None

    if MODEL_HASH_BYTES is None:
        chain_error = "registered_hashes.json not loaded — run register.py first"
        logger.warning(f"blockchain: skipped — {chain_error}")
    else:
        try:
            client       = get_client()
            chain_result = client.log_inference(
                model_hash  = MODEL_HASH_BYTES,
                input_hash  = input_hash_bytes,
                output_hash = output_hash_bytes,
            )
            logger.info(f"blockchain: inference_id = {chain_result.get('inference_id')}")
        except Exception as e:
            # Non-fatal: AI result is still returned, blockchain error is flagged
            chain_error = str(e)
            logger.error(f"blockchain: log_inference failed — {e}")

    # ── 4. Build response ─────────────────────────────────────────────────────
    response = {
        # AI results (unchanged from original)
        "trust_score":      result["trust_score"],
        "anomaly":          result["anomaly"],
        "cosine_distance":  result["cosine_distance"],
        "status":           result["status"],
        "filename":         file.filename,

        # Hashes (keccak256, bytes32-compatible)
        "input_hash":       bytes32_to_hex(input_hash_bytes),
        "output_hash":      bytes32_to_hex(output_hash_bytes),
        "model_hash":       MODEL_HASH_HEX,
        "dataset_hash":     DATASET_HASH_HEX,

        # Blockchain anchor
        "blockchain": {
            "inference_id":    chain_result.get("inference_id"),
            "tx_hash":         chain_result.get("tx_hash"),
            "block_number":    chain_result.get("block_number"),
            "polygonscan_url": (
                f"{POLYGONSCAN_BASE}/{chain_result['tx_hash']}"
                if chain_result.get("tx_hash") else None
            ),
            "error": chain_error,
        },
    }

    return jsonify(response), 200


@app.route("/lineage/<inference_id>", methods=["GET"])
def lineage(inference_id):
    """
    Given an inferenceId (0x-prefixed hex), return the full
    Dataset → Model → Inference lineage chain from the contract.
    Useful for the frontend audit/verification view.
    """
    try:
        client = get_client()
        data   = client.get_lineage(inference_id)
        return jsonify(data), 200
    except Exception as e:
        logger.error(f"lineage lookup failed: {e}")
        return jsonify({"error": str(e)}), 500


@app.route("/health", methods=["GET"])
def health():
    status = {
        "status":               "AI server running",
        "model_hash_loaded":    MODEL_HASH_BYTES is not None,
        "dataset_hash_loaded":  DATASET_HASH_BYTES is not None,
    }

    # Check blockchain connectivity
    try:
        client = get_client()
        status["blockchain_connected"] = client.w3.is_connected()
        status["registrar_wallet"]     = client.address
    except Exception as e:
        status["blockchain_connected"] = False
        status["blockchain_error"]     = str(e)

    return jsonify(status), 200


if __name__ == "__main__":
    app.run(debug=True, port=5000)