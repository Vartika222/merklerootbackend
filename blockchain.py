"""
blockchain.py
─────────────────────────────────────────────────────────────────────────────
BioLedger blockchain bridge for the Python AI backend.

Responsibilities:
  1. Compute keccak256 hashes (bytes32-compatible, matching Solidity)
  2. Register dataset version  → registerDatasetVersion()
  3. Register model version    → registerModelVersion()
  4. Log inference record      → logInference()
  5. Read lineage              → getLineage()

All on-chain calls are signed by the REGISTRAR wallet defined in .env.

Environment variables required:
  BLOCKCHAIN_RPC_URL       — e.g. http://127.0.0.1:8545 or Polygon Amoy RPC
  REGISTRAR_PRIVATE_KEY    — private key of the wallet holding REGISTRAR_ROLE
  BIOLEDGER_CONTRACT_ADDR  — deployed BioLedger contract address
  BIOLEDGER_ABI_PATH       — path to BioLedger.json artifact (default: auto-resolved)
"""

import os
import json
import hashlib
import pickle
import logging
from pathlib import Path

from web3 import Web3
from web3.middleware import ExtraDataToPOAMiddleware
from eth_account import Account
from dotenv import load_dotenv

load_dotenv()

logger = logging.getLogger(__name__)

# ── Config ────────────────────────────────────────────────────────────────────

RPC_URL          = os.getenv("BLOCKCHAIN_RPC_URL", "http://127.0.0.1:8545")
PRIVATE_KEY      = os.getenv("REGISTRAR_PRIVATE_KEY")
CONTRACT_ADDRESS = os.getenv("BIOLEDGER_CONTRACT_ADDR")

# Default ABI path: sibling bioledger/ project's Hardhat artifact
_DEFAULT_ABI_PATH = Path(__file__).parent.parent / (
    "bioledger/artifacts/contracts/core/BioLedger.sol/BioLedger.json"
)
ABI_PATH = Path(os.getenv("BIOLEDGER_ABI_PATH", str(_DEFAULT_ABI_PATH)))


# ── Hashing ───────────────────────────────────────────────────────────────────

def keccak256_file(filepath: str) -> bytes:
    """
    Compute keccak256 of raw file bytes.
    Returns 32 raw bytes — pass to Web3 contract calls directly.
    """
    with open(filepath, "rb") as f:
        data = f.read()
    return Web3.keccak(data)


def keccak256_bytes(data: bytes) -> bytes:
    """keccak256 of arbitrary bytes. Returns 32 raw bytes."""
    return Web3.keccak(data)


def keccak256_dict(payload: dict) -> bytes:
    """
    Deterministic keccak256 of a dict payload.
    Keys are sorted, floats rounded to 8dp, serialized as canonical JSON.
    Used for inference input/output hashing.
    """
    import math

    def normalize(val):
        if isinstance(val, dict):
            return {k: normalize(v) for k, v in sorted(val.items())}
        if isinstance(val, list):
            return [normalize(v) for v in val]
        if isinstance(val, float):
            if math.isnan(val) or math.isinf(val):
                raise ValueError(f"blockchain: non-serializable float: {val}")
            return round(val, 8)
        return val

    normalized = normalize(payload)
    # separators=(',', ':') removes all whitespace — fully deterministic
    canonical  = json.dumps(normalized, separators=(",", ":"), sort_keys=True)
    return Web3.keccak(text=canonical)


def bytes32_to_hex(b: bytes) -> str:
    """Convert raw 32 bytes to 0x-prefixed hex string."""
    return "0x" + b.hex()


# ── Client ────────────────────────────────────────────────────────────────────

class BioLedgerClient:
    """
    Thin wrapper around the BioLedger smart contract.
    One instance per process — instantiate once and reuse.

    Example:
        client = BioLedgerClient()
        result = client.log_inference(model_hash, input_hash, output_hash)
    """

    def __init__(self):
        if not PRIVATE_KEY:
            raise EnvironmentError("blockchain: REGISTRAR_PRIVATE_KEY not set in .env")
        if not CONTRACT_ADDRESS:
            raise EnvironmentError("blockchain: BIOLEDGER_CONTRACT_ADDR not set in .env")
        if not ABI_PATH.exists():
            raise FileNotFoundError(
                f"blockchain: ABI not found at {ABI_PATH}. "
                "Run 'npm run compile' in the bioledger/ directory first."
            )

        self.w3 = Web3(Web3.HTTPProvider(RPC_URL))

        # Polygon / PoA chains need this middleware
        self.w3.middleware_onion.inject(ExtraDataToPOAMiddleware, layer=0)

        if not self.w3.is_connected():
            raise ConnectionError(f"blockchain: Cannot connect to RPC at {RPC_URL}")

        self.account = Account.from_key(PRIVATE_KEY)
        self.address = self.account.address
        logger.info(f"blockchain: Connected — wallet {self.address}")

        with open(ABI_PATH) as f:
            artifact = json.load(f)

        self.contract = self.w3.eth.contract(
            address=Web3.to_checksum_address(CONTRACT_ADDRESS),
            abi=artifact["abi"],
        )

    # ── Internal tx helper ────────────────────────────────────────────────────

    def _send(self, fn):
        """
        Build, sign, and send a contract transaction.
        Returns the transaction receipt.
        """
        nonce    = self.w3.eth.get_transaction_count(self.address)
        gas_est  = fn.estimate_gas({"from": self.address})

        tx = fn.build_transaction({
            "from":     self.address,
            "nonce":    nonce,
            "gas":      int(gas_est * 1.2),   # 20% buffer
            "gasPrice": self.w3.eth.gas_price,
        })

        signed  = self.w3.eth.account.sign_transaction(tx, PRIVATE_KEY)
        tx_hash = self.w3.eth.send_raw_transaction(signed.raw_transaction)

        logger.info(f"blockchain: tx sent → {tx_hash.hex()}")

        receipt = self.w3.eth.wait_for_transaction_receipt(tx_hash, timeout=120)

        if receipt.status != 1:
            raise RuntimeError(
                f"blockchain: transaction reverted — tx {tx_hash.hex()}"
            )

        logger.info(f"blockchain: confirmed — block {receipt.blockNumber}")
        return receipt

    # ── Dataset ───────────────────────────────────────────────────────────────

    def register_dataset(
        self,
        dataset_hash: bytes,
        metadata_uri: str = ""
    ) -> dict:
        """
        Register a dataset version on-chain.

        Args:
            dataset_hash:  32 bytes — keccak256 Merkle root of dataset files.
            metadata_uri:  IPFS CID string. Can be empty.

        Returns:
            dict with tx_hash, block_number, dataset_hash_hex
        """
        # Check if already registered — avoid wasting gas
        already = self.contract.functions.datasetExists(dataset_hash).call()
        if already:
            logger.info("blockchain: dataset already registered, skipping")
            return {
                "status":           "already_registered",
                "dataset_hash_hex": bytes32_to_hex(dataset_hash),
            }

        fn      = self.contract.functions.registerDatasetVersion(dataset_hash, metadata_uri)
        receipt = self._send(fn)

        return {
            "status":           "registered",
            "tx_hash":          receipt.transactionHash.hex(),
            "block_number":     receipt.blockNumber,
            "dataset_hash_hex": bytes32_to_hex(dataset_hash),
        }

    # ── Model ─────────────────────────────────────────────────────────────────

    def register_model(
        self,
        model_hash:   bytes,
        dataset_hash: bytes,
        metadata_uri: str = ""
    ) -> dict:
        """
        Register a model version on-chain, linked to a dataset.

        Args:
            model_hash:    32 bytes — keccak256 of model artifact (centroid.pkl).
            dataset_hash:  32 bytes — must match a registered dataset.
            metadata_uri:  IPFS CID string. Can be empty.

        Returns:
            dict with tx_hash, block_number, model_hash_hex
        """
        already = self.contract.functions.modelExists(model_hash).call()
        if already:
            logger.info("blockchain: model already registered, skipping")
            return {
                "status":         "already_registered",
                "model_hash_hex": bytes32_to_hex(model_hash),
            }

        fn      = self.contract.functions.registerModelVersion(
            model_hash, dataset_hash, metadata_uri
        )
        receipt = self._send(fn)

        return {
            "status":         "registered",
            "tx_hash":        receipt.transactionHash.hex(),
            "block_number":   receipt.blockNumber,
            "model_hash_hex": bytes32_to_hex(model_hash),
        }

    # ── Inference ─────────────────────────────────────────────────────────────

    def log_inference(
        self,
        model_hash:  bytes,
        input_hash:  bytes,
        output_hash: bytes,
    ) -> dict:
        """
        Log an inference record on-chain.

        Args:
            model_hash:   32 bytes — must match a registered model.
            input_hash:   32 bytes — keccak256 of canonical inference input.
            output_hash:  32 bytes — keccak256 of canonical inference output.

        Returns:
            dict with inference_id, tx_hash, block_number
        """
        fn      = self.contract.functions.logInference(
            model_hash, input_hash, output_hash
        )
        receipt = self._send(fn)

        # Parse InferenceLogged event to extract inferenceId
        inference_id = None
        try:
            logs = self.contract.events.InferenceLogged().process_receipt(receipt)
            if logs:
                inference_id = bytes32_to_hex(logs[0]["args"]["inferenceId"])
        except Exception as e:
            logger.warning(f"blockchain: could not parse InferenceLogged event: {e}")

        return {
            "status":        "logged",
            "inference_id":  inference_id,
            "tx_hash":       receipt.transactionHash.hex(),
            "block_number":  receipt.blockNumber,
        }

    # ── Lineage Read ──────────────────────────────────────────────────────────

    def get_lineage(self, inference_id_hex: str) -> dict:
        """
        Fetch full lineage for an inference ID.
        Returns the complete Dataset → Model → Inference chain.

        Args:
            inference_id_hex: 0x-prefixed hex string (as returned by log_inference)

        Returns:
            dict with inference, model, dataset structs
        """
        inference_id_bytes = bytes.fromhex(inference_id_hex.replace("0x", ""))

        inference_raw, model_raw, dataset_raw = (
            self.contract.functions.getLineage(inference_id_bytes).call()
        )

        def parse_record(raw, fields):
            return dict(zip(fields, raw))

        inference = parse_record(inference_raw, [
            "inferenceId", "modelHash", "inputHash",
            "outputHash", "timestamp", "calledBy", "exists"
        ])
        model = parse_record(model_raw, [
            "modelHash", "datasetHash", "version",
            "timestamp", "metadataURI", "registeredBy", "exists"
        ])
        dataset = parse_record(dataset_raw, [
            "datasetHash", "version", "timestamp",
            "metadataURI", "registeredBy", "exists"
        ])

        # Convert bytes32 fields to hex for JSON serialization
        for record in [inference, model, dataset]:
            for key, val in record.items():
                if isinstance(val, bytes):
                    record[key] = bytes32_to_hex(val)

        return {
            "inference": inference,
            "model":     model,
            "dataset":   dataset,
        }


# ── Module-level singleton ────────────────────────────────────────────────────
# Instantiated once on import. If env vars are missing, raises immediately
# so you catch it at startup not mid-request.

_client: BioLedgerClient | None = None


def get_client() -> BioLedgerClient:
    global _client
    if _client is None:
        _client = BioLedgerClient()
    return _client