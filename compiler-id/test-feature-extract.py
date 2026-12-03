
import re
from collections import Counter
import json
from pathlib import Path

BinPath = "/stuff/datasets/BinBench" # my bin bench path
base = Path(BinPath)

labels_path = (
    base / "datapoints/datapoints/train/compiler-provenance/"
    "compiler-provenance-train.jsonl"
)
index_path = (
    base / "datapoints/datapoints/train/compiler-provenance/"
    "compiler-provenance-index-train.json"
)

with open(labels_path) as f:
    all_records = [json.loads(line) for line in f]

with open(index_path) as f:
    datapoint_index = json.load(f)

# Development subset: first 1,000 records in JSONL order.
dev_records = all_records[:1000]

# Fixed mnemonic vocabulary
MNEMONICS = [
    "MOV", "MOVZX", "MOVSX", "MOVSXD", "LEA",
    "CMP", "TEST",
    "ADD", "SUB", "IMUL", "MUL", "DIV", "IDIV", "INC", "DEC",
    "AND", "OR", "XOR", "NOT", "SHL", "SHR", "SAR",
    "PUSH", "POP",
    "CALL", "RET",
    "JMP", "JE", "JNE", "JZ", "JNZ",
    "JG", "JGE", "JL", "JLE", "JA", "JAE", "JB", "JBE",
    "NOP",
]

CATEGORY_NAMES = [
    "arithmetic",
    "logical",
    "comparison",
    "data_movement",
    "stack",
    "branch",
    "call",
    "return",
    "other",
]


def normalize_mnemonic(code):
    """Extract and normalize the mnemonic from an assembly instruction."""
    if not isinstance(code, str) or not code.strip():
        return None

    parts = code.strip().upper().split()

    # Remove common instruction prefixes.
    while parts and parts[0] in {"LOCK", "REP", "REPE", "REPNE", "REPNZ", "REPZ"}:
        parts.pop(0)

    if not parts:
        return None

    mnemonic = parts[0].strip()

    # Normalize common x86 spelling variants.
    aliases = {
        "CALLQ": "CALL",
        "RETQ": "RET",
        "RETN": "RET",
        "RETNQ": "RET",
        "RETFQ": "RETF",
        "IRETQ": "IRET",
        "JZ": "JZ",
        "JNZ": "JNZ",
    }

    return aliases.get(mnemonic, mnemonic)


def get_instruction_category(mnemonic):
    """Assign exactly one primary category to an instruction."""

    arithmetic = {
        "ADD", "ADC", "SUB", "SBB", "MUL", "IMUL",
        "DIV", "IDIV", "INC", "DEC", "NEG",
    }

    logical = {
        "AND", "OR", "XOR", "NOT",
        "SHL", "SHR", "SAR", "SAL",
        "ROL", "ROR", "RCL", "RCR",
    }

    comparison = {
        "CMP", "TEST", "COMISS", "UCOMISS",
        "COMISD", "UCOMISD",
    }

    data_movement = {
        "MOV", "MOVZX", "MOVSX", "MOVSXD",
        "LEA", "XCHG",
    }

    stack = {
        "PUSH", "POP", "ENTER", "LEAVE",
        "PUSHA", "POPA",
    }

    # Exact call/return handling.
    if mnemonic == "CALL":
        return "call"

    if mnemonic in {"RET", "RETF", "IRET"}:
        return "return"

    if mnemonic in arithmetic:
        return "arithmetic"

    if mnemonic in logical:
        return "logical"

    if mnemonic in comparison:
        return "comparison"

    if mnemonic in data_movement or mnemonic.startswith(("CMOV", "SET")):
        return "data_movement"

    if mnemonic in stack:
        return "stack"

    # Known jump and loop families.
    if (
        mnemonic == "JMP"
        or mnemonic.startswith("J")
        or mnemonic.startswith("LOOP")
    ):
        return "branch"

    return "other"


def has_explicit_memory_operand(code):
    if not isinstance(code, str):
        return False

    mnemonic = normalize_mnemonic(code)

    if mnemonic == "LEA":
        return False

    if "[" in code and "]" in code:
        return True

    if re.search(r"-?(?:0x[0-9A-F]+|\d+)?\s*\([^)]*\)", code.upper()):
        return True

    return False


def count_machine_code_bytes(op_code):
    """Count bytes represented by an instruction's hexadecimal opcode."""
    if not isinstance(op_code, str):
        return None

    tokens = op_code.strip().split()

    if not tokens:
        return 0

    if all(re.fullmatch(r"[0-9A-Fa-f]{2}", token) for token in tokens):
        return len(tokens)

    return None

def resolve_function(record):
        """Resolve a datapoint record to its function JSON."""
        datapoint_id = str(record["datapoint_id"])
        relative_path = datapoint_index[datapoint_id].lstrip("/")
        return base / "json" / relative_path

def extract_features(function_data):
    """Convert one function JSON object into a fixed numerical feature vector."""

    asm = function_data.get("asm")

    if not isinstance(asm, dict):
        raise ValueError("Missing or invalid asm dictionary")

    category_counts = Counter()
    mnemonic_counts = Counter()

    total_instructions = 0
    total_code_bytes = 0
    memory_access_count = 0
    invalid_opcodes = 0

    for block_address, instructions in asm.items():

        if not isinstance(instructions, dict):
            raise ValueError(
                f"Malformed basic block {block_address}: expected dictionary"
            )

        for instruction_address, instruction in instructions.items():

            if not isinstance(instruction, dict):
                raise ValueError(
                    f"Malformed instruction at {instruction_address}"
                )

            code = instruction.get("code")
            op_code = instruction.get("op_code")

            if not isinstance(code, str):
                raise ValueError(
                    f"Missing or invalid assembly code at {instruction_address}"
                )

            mnemonic = normalize_mnemonic(code)

            if mnemonic is None:
                raise ValueError(
                    f"Could not parse mnemonic at {instruction_address}"
                )

            total_instructions += 1
            category = get_instruction_category(mnemonic)

            category_counts[category] += 1

            if mnemonic in MNEMONICS:
                mnemonic_counts[mnemonic] += 1

            if has_explicit_memory_operand(code):
                memory_access_count += 1

            byte_count = count_machine_code_bytes(op_code)

            if byte_count is None:
                invalid_opcodes += 1
            else:
                total_code_bytes += byte_count

    # Absolute feature counts.
    features = {
        "total_instructions": total_instructions,
        "total_code_bytes": total_code_bytes,
        "basic_block_count": len(asm),
        "memory_access_count": memory_access_count,
    }

    for category in CATEGORY_NAMES:
        features[f"{category}_count"] = category_counts[category]

    for mnemonic in MNEMONICS:
        features[f"{mnemonic.lower()}_count"] = mnemonic_counts[mnemonic]

    # Relative frequencies.
    denominator = total_instructions

    for category in CATEGORY_NAMES:
        count = category_counts[category]
        features[f"{category}_frequency"] = (
            count / denominator if denominator else 0.0
        )

    features["memory_access_frequency"] = (
        memory_access_count / denominator if denominator else 0.0
    )

    for mnemonic in MNEMONICS:
        count = mnemonic_counts[mnemonic]
        features[f"{mnemonic.lower()}_frequency"] = (
            count / denominator if denominator else 0.0
        )

    # Diagnostics, not model features.
    diagnostics = {
        "invalid_opcodes": invalid_opcodes,
        "instruction_count": total_instructions,
    }

    return features, diagnostics

# -----
def run_extractor():
    feature_rows = []
    extraction_errors = []
    metadata_mismatches = []
    opcode_warnings = []

    for record in dev_records:
        datapoint_id = str(record["datapoint_id"])

        try:
            function_path = resolve_function(record)

            with open(function_path) as f:
                function_data = json.load(f)

            # Check compiler metadata against the label record.
            if function_data.get("compiler") != record["compiler"]:
                metadata_mismatches.append({
                    "id": datapoint_id,
                    "label": record["compiler"],
                    "json_compiler": function_data.get("compiler"),
                    "path": str(function_path),
                })

            features, diagnostics = extract_features(function_data)

            # Keep metadata and target separate from numerical model features.
            row = {
                "datapoint_id": datapoint_id,
                "compiler": record["compiler"],
                "compiler_family": (
                    1 if record["compiler"].startswith("clang") else 0
                ),
                "opt_level": function_data.get("opt_level"),
                "package": function_data.get("package"),
                "origin_file": function_data.get("origin_file"),
                "function_name": function_data.get("name"),
                **features,
            }

            feature_rows.append(row)

            if diagnostics["invalid_opcodes"]:
                opcode_warnings.append({
                    "id": datapoint_id,
                    "invalid_opcodes": diagnostics["invalid_opcodes"],
                })

        except Exception as e:
            extraction_errors.append({
                "id": datapoint_id,
                "error": repr(e),
            })


    # Verify that all feature vectors have the same numerical columns.
    feature_columns = [
        key for key in feature_rows[0]
        if key not in {
            "datapoint_id", "compiler", "opt_level",
            "package", "origin_file", "function_name",
        }
    ] if feature_rows else []

    consistent_vectors = all(
        set(row.keys()) == set(feature_rows[0].keys())
        for row in feature_rows
    ) if feature_rows else False

    print("Datapoints requested:", len(dev_records))
    print("Successfully extracted:", len(feature_rows))
    print("Extraction errors:", len(extraction_errors))
    print("Compiler metadata mismatches:", len(metadata_mismatches))
    print("Datapoints with invalid opcode fields:", len(opcode_warnings))
    print("Consistent feature vectors:", consistent_vectors)
    print("Number of numerical features:", len(feature_columns))

    if extraction_errors:
        print("\nFirst extraction errors:")
        for error in extraction_errors[:10]:
            print(error)

    if metadata_mismatches:
        print("\nFirst metadata mismatches:")
        for mismatch in metadata_mismatches[:10]:
            print(mismatch)

    if opcode_warnings:
        print("\nFirst opcode warnings:")
        for warning in opcode_warnings[:10]:
            print(warning)

    
    def initial_verifications():
        if feature_rows:
            # Check that category counts sum to total instructions.
                category_sum_errors = [
                    row["datapoint_id"]
                    for row in feature_rows
                    if sum(row[f"{category}_count"] for category in CATEGORY_NAMES)
                    != row["total_instructions"]
                ]
        
                # Every relative frequency should be between 0 and 1.
                invalid_frequencies = [
                    row["datapoint_id"]
                    for row in feature_rows
                    if any(
                        not 0.0 <= row[column] <= 1.0
                        for column in feature_columns
                        if column.endswith("_frequency")
                    )
                ]
        
                # Verify that the sum of primary category frequencies is 1
                # for non-empty functions, and 0 for empty functions.
                invalid_category_frequencies = [
                    row["datapoint_id"]
                    for row in feature_rows
                    if abs(
                        sum(row[f"{category}_frequency"] for category in CATEGORY_NAMES)
                        - (1.0 if row["total_instructions"] else 0.0)
                    ) > 1e-9
                ]
        
                print("Category count inconsistencies:", len(category_sum_errors))
                print("Invalid frequencies:", len(invalid_frequencies))
                print("Category frequency inconsistencies:", len(invalid_category_frequencies))
        
                print("\nExample extracted feature vector:")
                for key, value in feature_rows[0].items():
                    print(f"{key}: {value}")

def main():
    run_extractor()

if __name__ == "__main__":
    main()