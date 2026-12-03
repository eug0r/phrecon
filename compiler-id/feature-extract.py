import json
import csv
import re
from pathlib import Path
from collections import Counter, defaultdict


# ============================================================
# 1. CONFIGURATION
# ============================================================

BinPath = "/stuff/datasets/BinBench"

# Set to 1000 for initial development.
# Set to None to process the entire dataset.
FEATURE_LIMIT = None

LABELS_PATH = (
    "datapoints/datapoints/train/compiler-provenance/"
    "compiler-provenance-train.jsonl"
)

INDEX_PATH = (
    "datapoints/datapoints/train/compiler-provenance/"
    "compiler-provenance-index-train.json"
)

OUTPUT_DIR = "processed_features"


# ============================================================
# 2. FEATURE DEFINITIONS
# ============================================================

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

ARITHMETIC = {
    "ADD", "ADC", "SUB", "SBB", "MUL", "IMUL",
    "DIV", "IDIV", "INC", "DEC", "NEG",
}

LOGICAL = {
    "AND", "OR", "XOR", "NOT",
    "SHL", "SHR", "SAR", "SAL",
    "ROL", "ROR", "RCL", "RCR",
}

COMPARISON = {
    "CMP", "TEST", "COMISS", "UCOMISS",
    "COMISD", "UCOMISD",
}

DATA_MOVEMENT = {
    "MOV", "MOVZX", "MOVSX", "MOVSXD",
    "LEA", "XCHG",
}

STACK = {
    "PUSH", "POP", "ENTER", "LEAVE",
    "PUSHA", "POPA",
}

RETURNS = {
    "RET", "RETF", "IRET",
}

# Known conditional and unconditional x86 jump mnemonics.
BRANCHES = {
    "JMP",
    "JO", "JNO", "JB", "JNAE", "JC",
    "JAE", "JNB", "JNC",
    "JE", "JZ", "JNE", "JNZ",
    "JBE", "JNA", "JA", "JNBE",
    "JS", "JNS",
    "JP", "JPE", "JNP", "JPO",
    "JL", "JNGE", "JGE", "JNL",
    "JLE", "JNG", "JG", "JNLE",
    "JCXZ", "JECXZ", "JRCXZ",
    "LOOP", "LOOPE", "LOOPZ", "LOOPNE", "LOOPNZ",
}


# ============================================================
# 3. DATASET LOADING AND PATH RESOLUTION
# ============================================================

def load_dataset_metadata():
    """Load JSONL labels and datapoint-to-file index."""

    base = Path(BinPath)

    labels_path = base / LABELS_PATH
    index_path = base / INDEX_PATH

    with open(labels_path, "r") as f:
        records = [json.loads(line) for line in f if line.strip()]

    with open(index_path, "r") as f:
        datapoint_index = json.load(f)

    return records, datapoint_index


def resolve_function_path(record, datapoint_index):
    """Resolve a datapoint record to its function JSON file."""

    datapoint_id = str(record["datapoint_id"])

    if datapoint_id not in datapoint_index:
        raise KeyError(f"Datapoint ID {datapoint_id} missing from index")

    relative_path = datapoint_index[datapoint_id].lstrip("/")

    return Path(BinPath) / "json" / relative_path


# ============================================================
# 4. ASSEMBLY PARSING HELPERS
# ============================================================

def normalize_mnemonic(code):
    """Extract and normalize an instruction mnemonic."""

    if not isinstance(code, str) or not code.strip():
        return None

    parts = code.strip().upper().split()

    # Remove common instruction prefixes.
    while parts and parts[0] in {
        "LOCK", "REP", "REPE", "REPNE", "REPNZ", "REPZ"
    }:
        parts.pop(0)

    if not parts:
        return None

    mnemonic = parts[0].strip()

    aliases = {
        "CALLQ": "CALL",
        "RETQ": "RET",
        "RETN": "RET",
        "RETNQ": "RET",
        "RETFQ": "RETF",
        "IRETQ": "IRET",
    }

    return aliases.get(mnemonic, mnemonic)


def get_instruction_category(mnemonic):
    """Assign exactly one primary category to an instruction."""

    if mnemonic == "CALL":
        return "call"

    if mnemonic in RETURNS:
        return "return"

    if mnemonic in ARITHMETIC:
        return "arithmetic"

    if mnemonic in LOGICAL:
        return "logical"

    if mnemonic in COMPARISON:
        return "comparison"

    if (
        mnemonic in DATA_MOVEMENT
        or mnemonic.startswith(("CMOV", "SET"))
    ):
        return "data_movement"

    if mnemonic in STACK:
        return "stack"

    if mnemonic in BRANCHES:
        return "branch"

    return "other"


def has_explicit_memory_operand(code):
    """
    Detect explicit memory operands in Intel or AT&T syntax.

    LEA is excluded because it computes an effective address
    without accessing the referenced memory.
    """

    if not isinstance(code, str):
        return False

    mnemonic = normalize_mnemonic(code)

    if mnemonic == "LEA":
        return False

    # Intel syntax: [RAX], [RBP-0x10], etc.
    if "[" in code and "]" in code:
        return True

    # AT&T syntax: (%rax), -0x10(%rbp), etc.
    if re.search(
        r"-?(?:0x[0-9A-F]+|\d+)?\s*\([^)]*\)",
        code.upper()
    ):
        return True

    return False


def count_machine_code_bytes(op_code):
    """
    Count bytes in a space-separated hexadecimal opcode string.

    Returns None when the opcode is missing or malformed.
    """

    if not isinstance(op_code, str):
        return None

    tokens = op_code.strip().split()

    if not tokens:
        return 0

    if all(
        re.fullmatch(r"[0-9A-Fa-f]{2}", token)
        for token in tokens
    ):
        return len(tokens)

    return None


# ============================================================
# 5. FEATURE EXTRACTION
# ============================================================

def extract_features(function_data):
    """
    Extract numerical features from one function JSON.

    Returns:
        features: fixed-length numerical feature dictionary
        diagnostics: extraction-related diagnostic information
    """

    asm = function_data.get("asm")

    if not isinstance(asm, dict):
        raise ValueError("Missing or invalid asm dictionary")

    category_counts = Counter()
    mnemonic_counts = Counter()
    other_mnemonics = Counter()

    total_instructions = 0
    total_code_bytes = 0
    memory_access_count = 0
    invalid_opcodes = 0

    for block_address, instructions in asm.items():

        if not isinstance(instructions, dict):
            raise ValueError(
                f"Malformed basic block: {block_address}"
            )

        for instruction_address, instruction in instructions.items():

            if not isinstance(instruction, dict):
                raise ValueError(
                    f"Malformed instruction: {instruction_address}"
                )

            code = instruction.get("code")
            op_code = instruction.get("op_code")

            if not isinstance(code, str):
                raise ValueError(
                    f"Missing or invalid assembly code: "
                    f"{instruction_address}"
                )

            mnemonic = normalize_mnemonic(code)

            if mnemonic is None:
                raise ValueError(
                    f"Could not parse mnemonic: {instruction_address}"
                )

            total_instructions += 1

            category = get_instruction_category(mnemonic)
            category_counts[category] += 1

            if mnemonic in MNEMONICS:
                mnemonic_counts[mnemonic] += 1

            if category == "other":
                other_mnemonics[mnemonic] += 1

            if has_explicit_memory_operand(code):
                memory_access_count += 1

            byte_count = count_machine_code_bytes(op_code)

            if byte_count is None:
                invalid_opcodes += 1
            else:
                total_code_bytes += byte_count

    # --------------------------------------------------------
    # Absolute counts
    # --------------------------------------------------------

    features = {
        "total_instructions": total_instructions,
        "total_code_bytes": total_code_bytes,
        "basic_block_count": len(asm),
        "memory_access_count": memory_access_count,
    }

    for category in CATEGORY_NAMES:
        features[f"{category}_count"] = category_counts[category]

    for mnemonic in MNEMONICS:
        features[f"{mnemonic.lower()}_count"] = (
            mnemonic_counts[mnemonic]
        )

    # --------------------------------------------------------
    # Relative frequencies
    # --------------------------------------------------------

    denominator = total_instructions

    for category in CATEGORY_NAMES:
        count = category_counts[category]

        features[f"{category}_frequency"] = (
            count / denominator if denominator else 0.0
        )

    features["memory_access_frequency"] = (
        memory_access_count / denominator
        if denominator else 0.0
    )

    for mnemonic in MNEMONICS:
        count = mnemonic_counts[mnemonic]

        features[f"{mnemonic.lower()}_frequency"] = (
            count / denominator if denominator else 0.0
        )

    # --------------------------------------------------------
    # Diagnostics
    # --------------------------------------------------------

    diagnostics = {
        "invalid_opcodes": invalid_opcodes,
        "instruction_count": total_instructions,
        "other_mnemonics": other_mnemonics,
    }

    return features, diagnostics


# ============================================================
# 6. MAIN DATASET EXTRACTION
# ============================================================

def extract_dataset():
    """
    Process the configured dataset subset and write feature vectors.

    FEATURE_LIMIT = 1000 -> first 1000 JSONL records
    FEATURE_LIMIT = None -> entire dataset
    """

    records, datapoint_index = load_dataset_metadata()

    if FEATURE_LIMIT is not None:
        records = records[:FEATURE_LIMIT]

    feature_rows = []
    extraction_errors = []
    metadata_mismatches = []
    opcode_warnings = []

    print(f"Datapoints requested: {len(records)}")

    for record in records:

        datapoint_id = str(record["datapoint_id"])

        try:
            function_path = resolve_function_path(
                record, datapoint_index
            )

            with open(function_path, "r") as f:
                function_data = json.load(f)

            # Verify compiler metadata.
            if function_data.get("compiler") != record["compiler"]:
                metadata_mismatches.append({
                    "id": datapoint_id,
                    "label": record["compiler"],
                    "json_compiler": function_data.get("compiler"),
                    "path": str(function_path),
                })

            features, diagnostics = extract_features(function_data)

            compiler = record["compiler"]

            if compiler.startswith("gcc"):
                compiler_family = 0
            elif compiler.startswith("clang"):
                compiler_family = 1
            else:
                raise ValueError(
                    f"Unrecognized compiler label: {compiler}"
                )

            # Metadata is retained in the output but excluded
            # from the numerical feature vector.
            row = {
                "datapoint_id": datapoint_id,
                "compiler": compiler,
                "compiler_family": compiler_family,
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

    # --------------------------------------------------------
    # Write CSV output
    # --------------------------------------------------------

    if feature_rows:

        output_dir = Path(BinPath) / OUTPUT_DIR
        output_dir.mkdir(parents=True, exist_ok=True)

        suffix = (
            str(FEATURE_LIMIT)
            if FEATURE_LIMIT is not None
            else "full"
        )

        output_path = (
            output_dir / f"compiler_features_{suffix}.csv"
        )

        fieldnames = list(feature_rows[0].keys())

        with open(output_path, "w", newline="") as f:
            writer = csv.DictWriter(
                f,
                fieldnames=fieldnames
            )

            writer.writeheader()
            writer.writerows(feature_rows)

        print(f"Output saved to: {output_path}")

    else:
        output_path = None

    print("\nExtraction summary:")
    print("Successfully extracted:", len(feature_rows))
    print("Extraction errors:", len(extraction_errors))
    print("Compiler metadata mismatches:", len(metadata_mismatches))
    print("Datapoints with invalid opcode fields:", len(opcode_warnings))

    # error details:
    print("\n--- Extraction error details ---")

    for error in extraction_errors[:30]:
        print(error)

    print("\nError categories:")
    error_categories = Counter(
        error["error"].split(":")[0]
        for error in extraction_errors
    )

    for category, count in error_categories.most_common():
        print(f"{category}: {count}")
    # --------------------------------------------------------
    # Optional diagnostics
    # Uncomment these calls when needed.
    # --------------------------------------------------------

    run_diagnostics(feature_rows, extraction_errors,
                     metadata_mismatches, opcode_warnings)

    display_example_vectors(feature_rows)

    analyze_feature_statistics(feature_rows)

    analyze_other_mnemonics(feature_rows)

    return feature_rows, extraction_errors, output_path


# ============================================================
# 7. DIAGNOSTICS AND VALIDATION
# ============================================================

def run_diagnostics(
    feature_rows,
    extraction_errors,
    metadata_mismatches,
    opcode_warnings
):
    """Run extraction consistency and sanity checks."""

    print("\n--- Extraction diagnostics ---")

    print("Successfully extracted:", len(feature_rows))
    print("Extraction errors:", len(extraction_errors))
    print("Metadata mismatches:", len(metadata_mismatches))
    print("Invalid opcode records:", len(opcode_warnings))

    if not feature_rows:
        print("No feature rows available.")
        return

    keys = set(feature_rows[0].keys())

    consistent_vectors = all(
        set(row.keys()) == keys
        for row in feature_rows
    )

    feature_columns = [
        key for key in feature_rows[0]
        if key not in {
            "datapoint_id", "compiler", "opt_level",
            "package", "origin_file", "function_name",
        }
    ]

    category_sum_errors = [
        row["datapoint_id"]
        for row in feature_rows
        if sum(
            row[f"{category}_count"]
            for category in CATEGORY_NAMES
        ) != row["total_instructions"]
    ]

    invalid_frequencies = [
        row["datapoint_id"]
        for row in feature_rows
        if any(
            not 0.0 <= row[column] <= 1.0
            for column in feature_columns
            if column.endswith("_frequency")
        )
    ]

    category_frequency_errors = [
        row["datapoint_id"]
        for row in feature_rows
        if abs(
            sum(
                row[f"{category}_frequency"]
                for category in CATEGORY_NAMES
            )
            - (1.0 if row["total_instructions"] else 0.0)
        ) > 1e-9
    ]

    print("Consistent feature vectors:", consistent_vectors)
    print("Number of numerical features:", len(feature_columns))
    print("Category count inconsistencies:", len(category_sum_errors))
    print("Invalid frequencies:", len(invalid_frequencies))
    print(
        "Category frequency inconsistencies:",
        len(category_frequency_errors)
    )


def display_example_vectors(feature_rows, number=5):
    """Display a few complete extracted feature vectors."""

    print("\n--- Example feature vectors ---")

    for row in feature_rows[:number]:
        print(f"\nDatapoint ID: {row['datapoint_id']}")
        print(f"Compiler: {row['compiler']}")
        print(f"Function: {row['function_name']}")

        for key, value in row.items():
            if key not in {
                "datapoint_id", "compiler", "opt_level",
                "package", "origin_file", "function_name",
            }:
                print(f"{key}: {value}")


def analyze_feature_statistics(feature_rows):
    """Calculate basic statistics for numerical features."""

    print("\n--- Feature statistics ---")

    if not feature_rows:
        return

    excluded = {
        "datapoint_id", "compiler", "opt_level",
        "package", "origin_file", "function_name",
    }

    columns = [
        key for key in feature_rows[0]
        if key not in excluded
    ]

    for column in columns:

        values = [row[column] for row in feature_rows]

        mean = sum(values) / len(values)

        variance = sum(
            (value - mean) ** 2
            for value in values
        ) / len(values)

        std = variance ** 0.5

        print(
            f"{column:35} "
            f"mean={mean:12.4f} "
            f"std={std:12.4f} "
            f"min={min(values):10.4f} "
            f"max={max(values):10.4f}"
        )


def analyze_other_mnemonics(feature_rows):
    """
    Inspect the most common unclassified instructions.

    Re-parses the corresponding function JSON files.
    """

    print("\n--- Other mnemonic analysis ---")

    records, datapoint_index = load_dataset_metadata()

    if FEATURE_LIMIT is not None:
        records = records[:FEATURE_LIMIT]

    other_counts = Counter()

    for record in records:

        try:
            path = resolve_function_path(record, datapoint_index)

            with open(path, "r") as f:
                function_data = json.load(f)

            asm = function_data.get("asm", {})

            if not isinstance(asm, dict):
                continue

            for instructions in asm.values():

                if not isinstance(instructions, dict):
                    continue

                for instruction in instructions.values():

                    if not isinstance(instruction, dict):
                        continue

                    mnemonic = normalize_mnemonic(
                        instruction.get("code")
                    )

                    if mnemonic is None:
                        continue

                    if get_instruction_category(mnemonic) == "other":
                        other_counts[mnemonic] += 1

        except (OSError, json.JSONDecodeError, KeyError):
            continue

    for mnemonic, count in other_counts.most_common(30):
        print(f"{mnemonic:15} {count}")


# ============================================================
# 8. ENTRY POINT
# ============================================================

if __name__ == "__main__":
    feature_rows, extraction_errors, output_path = extract_dataset()
