from pathlib import Path
import json
from collections import Counter
import re
import statistics


BinPath = "/stuff/datasets/BinBench" # my bin bench path

# directory structure analysis
def print_tree(max_entries=3):
    root = Path(BinPath)

    if not root.is_dir():
        print(f"Invalid directory: {root}")
        return

    def walk(directory, prefix=""):
        try:
            entries = sorted(directory.iterdir(), key=lambda p: (p.is_file(), p.name.lower()))
        except PermissionError:
            print(prefix + "└── [Permission denied]")
            return

        displayed = entries[:max_entries]

        for i, entry in enumerate(displayed):
            is_last = i == len(displayed) - 1
            connector = "└── " if is_last else "├── "

            print(prefix + connector + entry.name)

            if entry.is_dir():
                extension = "    " if is_last else "│   "
                walk(entry, prefix + extension)

        omitted = len(entries) - len(displayed)
        if omitted:
            print(prefix + f"└── ... ({ omitted} more entries omitted)")

    print(root.name + "/")
    walk(root)


def enum_json_cmplr_prov():
    path = f"{BinPath}/datapoints/datapoints/train/compiler-provenance/compiler-provenance-train.jsonl"
    with open(path) as f:
        for i, line in enumerate(f):
            if i == 100:
                break

            data = json.loads(line)
            print(json.dumps(data, indent=2))
            print("-" * 60)

def enum_json_cmplr_prov_idx():
    path = f"{BinPath}/datapoints/datapoints/train/compiler-provenance/compiler-provenance-index-train.json"
    with open(path) as f:
        data = json.load(f)

    print(type(data))
    print(json.dumps(data, indent=2)[:10000])

def enum_json_datapoint():
    path = f"{BinPath}/json/libtool/clang-4/O0/lt__slist_cons.json"

    with open(path) as f:
        data = json.load(f)
    print(json.dumps(data, indent=2)[:10000])

def inspect_dataset_composition():
    path = f"{BinPath}/datapoints/datapoints/train/compiler-provenance/compiler-provenance-train.jsonl"
    compiler_counts = Counter()
    with open(path) as f:
        for line in f:
            data = json.loads(line)
            compiler_counts[data["compiler"]] += 1

    for compiler, count in sorted(compiler_counts.items()):
        print(f"{compiler:<12} {count:>8}")

    print("-" * 25)
    print(f"Total datapoints: {sum(compiler_counts.values())}")



def inspect_compiler_opt_distribution():
    base = Path(BinPath)

    labels_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-train.jsonl"
    )
    index_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-index-train.json"
    )

    with open(index_path) as f:
        index = json.load(f)

    counts = Counter()
    total = 0

    with open(labels_path) as f:
        for line in f:
            record = json.loads(line)

            compiler = record["compiler"]
            datapoint_id = str(record["datapoint_id"])

            family = "clang" if compiler.startswith("clang") else "gcc"

            relative_path = index[datapoint_id]
            path_parts = relative_path.strip("/").split("/")
            opt_level = path_parts[2]

            counts[(family, opt_level)] += 1
            total += 1

    print(f"Total datapoints: {total:,}\n")

    print(f"{'Family':<10} {'Opt level':<12} {'Count':>10} {'Percentage':>12}")
    print("-" * 48)

    for family in ["clang", "gcc"]:
        family_total = sum(
            counts[(family, opt)] for opt in ["O0", "O1", "O2", "O3"]
        )

        print(f"\n{family.upper()} — {family_total:,} datapoints")

        for opt in ["O0", "O1", "O2", "O3"]:
            count = counts[(family, opt)]
            percentage = count / total * 100
            print(f"{family:<10} {opt:<12} {count:>10,} {percentage:>11.2f}%")

    print("\nCombined optimization-level distribution:")
    print("-" * 48)

    for opt in ["O0", "O1", "O2", "O3"]:
        count = sum(counts[(family, opt)] for family in ["clang", "gcc"])
        print(f"{opt:<10} {count:>10,} {count / total * 100:>11.2f}%")

    return counts

def inspect_prefix_distribution(prefix_percentages=(1, 5, 10, 20, 50, 100),
                                 num_chunks=10):
    base = Path(BinPath)

    labels_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-train.jsonl"
    )
    index_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-index-train.json"
    )

    with open(index_path) as f:
        index = json.load(f)

    records = []

    with open(labels_path) as f:
        for line in f:
            record = json.loads(line)

            compiler = record["compiler"]
            datapoint_id = int(record["datapoint_id"])

            family = "clang" if compiler.startswith("clang") else "gcc"

            relative_path = index[str(datapoint_id)]
            opt_level = relative_path.strip("/").split("/")[2]

            records.append({
                "id": datapoint_id,
                "family": family,
                "opt": opt_level
            })

    total = len(records)

    # Check ordering and ID continuity.
    ids = [record["id"] for record in records]

    print(f"Total datapoints: {total:,}")
    print(f"First ID: {ids[0]}, Last ID: {ids[-1]}")
    print(f"IDs sequential in file order: {all(b > a for a, b in zip(ids, ids[1:]))}")

    full_counts = Counter(
        (record["family"], record["opt"]) for record in records
    )

    def print_distribution(subset, title):
        subset_total = len(subset)
        counts = Counter(
            (record["family"], record["opt"]) for record in subset
        )

        print(f"\n{title} — {subset_total:,} datapoints")
        print(f"{'Family':<10} {'Opt':<6} {'Count':>9} {'Percentage':>12}")
        print("-" * 40)

        for family in ["clang", "gcc"]:
            for opt in ["O0", "O1", "O2", "O3"]:
                count = counts[(family, opt)]
                percentage = count / subset_total * 100

                print(
                    f"{family:<10} {opt:<6} "
                    f"{count:>9,} {percentage:>11.2f}%"
                )

        clang_count = sum(counts[("clang", opt)] for opt in ["O0", "O1", "O2", "O3"])
        gcc_count = sum(counts[("gcc", opt)] for opt in ["O0", "O1", "O2", "O3"])

        print(f"Clang total: {clang_count:,} ({clang_count / subset_total * 100:.2f}%)")
        print(f"GCC total:   {gcc_count:,} ({gcc_count / subset_total * 100:.2f}%)")

    print("\n========== PREFIX DISTRIBUTIONS ==========")

    for percentage in prefix_percentages:
        prefix_size = max(1, int(total * percentage / 100))
        print_distribution(
            records[:prefix_size],
            f"First {percentage}%"
        )

    print("\n========== CHUNK DISTRIBUTIONS ==========")

    chunk_size = total // num_chunks

    for i in range(num_chunks):
        start = i * chunk_size
        end = total if i == num_chunks - 1 else (i + 1) * chunk_size

        print_distribution(
            records[start:end],
            f"Chunk {i + 1} (records {start:,}–{end - 1:,})"
        )

    return records

def inspect_function_groups():
    base = Path(BinPath)

    labels_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-train.jsonl"
    )
    index_path = (
        base / "datapoints/datapoints/train/compiler-provenance/"
        "compiler-provenance-index-train.json"
    )

    with open(index_path) as f:
        index = json.load(f)

    groups = {}
    missing = 0

    with open(labels_path) as f:
        for line in f:
            record = json.loads(line)

            datapoint_id = str(record["datapoint_id"])
            compiler = record["compiler"]

            relative_path = index[datapoint_id].lstrip("/")
            function_path = base / "json" / relative_path

            try:
                with open(function_path) as function_file:
                    function_data = json.load(function_file)
            except (FileNotFoundError, json.JSONDecodeError):
                missing += 1
                continue

            package = function_data.get("package")
            origin_file = function_data.get("origin_file")
            name = function_data.get("name")
            opt_level = function_data.get("opt_level")

            key = (package, origin_file, name)

            if None in key:
                missing += 1
                continue

            if key not in groups:
                groups[key] = []

            groups[key].append({
                "datapoint_id": datapoint_id,
                "compiler": compiler,
                "opt_level": opt_level,
                "path": relative_path
            })

    group_sizes = Counter(len(variants) for variants in groups.values())

    print(f"Total unique groups: {len(groups):,}")
    print(f"Datapoints successfully grouped: {sum(group_sizes.values()):,}")
    print(f"Missing/unusable records: {missing:,}")

    repeated_groups = sum(
        count for size, count in group_sizes.items() if size > 1
    )

    print(f"Groups with multiple datapoints: {repeated_groups:,}")

    print("\nGroup-size distribution:")
    for size, count in sorted(group_sizes.items()):
        print(f"{size:>3} datapoints: {count:>8,} groups")

    # Examine compiler and optimization diversity within groups.
    print("\nGroups with multiple compiler/optimization combinations:")

    diversity_counts = Counter()

    for variants in groups.values():
        combinations = {
            (variant["compiler"], variant["opt_level"])
            for variant in variants
        }
        diversity_counts[len(combinations)] += 1

    for diversity, count in sorted(diversity_counts.items()):
        print(f"{diversity:>3} distinct combinations: {count:>8,} groups")

    # Display a few examples.
    print("\nExample repeated groups:")

    shown = 0

    for key, variants in groups.items():
        if len(variants) > 1:
            print(f"\nGroup: {key}")

            for variant in variants[:10]:
                print(
                    f"  ID={variant['datapoint_id']}, "
                    f"compiler={variant['compiler']}, "
                    f"opt={variant['opt_level']}"
                )

            shown += 1

            if shown == 5:
                break

    return groups


def inspect_asm_structure():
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


    def resolve_function(record):
        """Resolve a datapoint record to its function JSON."""
        datapoint_id = str(record["datapoint_id"])
        relative_path = datapoint_index[datapoint_id].lstrip("/")
        return base / "json" / relative_path


    def inspect_asm_structure(record):
        """Return structural information about one function JSON."""
        path = resolve_function(record)

        with open(path) as f:
            data = json.load(f)

        asm = data.get("asm")
        cfg = data.get("cfg")

        blocks = []
        malformed_blocks = []

        if isinstance(asm, dict):
            for block_address, instructions in asm.items():
                if isinstance(instructions, dict):
                    blocks.append((block_address, instructions))
                else:
                    malformed_blocks.append(block_address)

        instruction_count = sum(len(instructions) for _, instructions in blocks)

        return {
            "id": record["datapoint_id"],
            "path": str(path),
            "label": record["compiler"],
            "json_compiler": data.get("compiler"),
            "opt_level": data.get("opt_level"),
            "package": data.get("package"),
            "function": data.get("name"),
            "asm_type": type(asm).__name__,
            "block_count": len(blocks),
            "instruction_count": instruction_count,
            "empty_blocks": sum(not instructions for _, instructions in blocks),
            "malformed_blocks": malformed_blocks,
            "cfg_type": type(cfg).__name__,
            "cfg_keys": list(cfg.keys()) if isinstance(cfg, dict) else None,
            "cfg_node_count": (
                len(cfg.get("nodes", [])) if isinstance(cfg, dict)
                and isinstance(cfg.get("nodes"), (list, dict)) else None
            ),
            "cfg_link_count": (
                len(cfg.get("links", [])) if isinstance(cfg, dict)
                and isinstance(cfg.get("links"), (list, dict)) else None
            ),
            "data": data,
        }


    # First choose examples covering compiler × optimization combinations.
    selected = {}
    for record in dev_records:
        compiler = record["compiler"]
        datapoint_id = str(record["datapoint_id"])
        relative_path = datapoint_index[datapoint_id].lstrip("/")
        parts = relative_path.split("/")

        if len(parts) >= 4:
            package, compiler_version, opt_level = parts[:3]
            key = (compiler_version.split("-")[0], opt_level, package)
            selected.setdefault(key, record)

    # Add examples from different function-size ranges.
    inspected = []
    for record in selected.values():
        try:
            inspected.append(inspect_asm_structure(record))
        except (OSError, json.JSONDecodeError, KeyError) as e:
            print("Inspection error:", record["datapoint_id"], repr(e))

    # Print concise summaries, not entire assembly listings.
    for item in inspected:
        print(
            f"ID={item['id']} | {item['label']} | {item['opt_level']} | "
            f"{item['package']} | {item['function']} | "
            f"blocks={item['block_count']} | instructions={item['instruction_count']} | "
            f"CFG={item['cfg_type']} nodes={item['cfg_node_count']} "
            f"links={item['cfg_link_count']} | empty_blocks={item['empty_blocks']}"
        )

    print("\nInspected files:", len(inspected))

    sizes = []

    for record in dev_records:
        try:
            item = inspect_asm_structure(record)
            sizes.append((item["instruction_count"], record))
        except (OSError, json.JSONDecodeError, KeyError):
            pass

    sizes.sort(key=lambda x: x[0])

    if sizes:
        for label, position in [
            ("Small", 0),
            ("Median", len(sizes) // 2),
            ("Large", len(sizes) - 1),
        ]:
            count, record = sizes[position]
            item = inspect_asm_structure(record)
            print(
                f"{label}: ID={item['id']}, instructions={count}, "
                f"compiler={item['label']}, opt={item['opt_level']}, "
                f"package={item['package']}, function={item['function']}"
            )


def main():
    # print_tree()
    # enum_json_cmplr_prov()
    # enum_json_cmplr_prov_idx()
    # enum_json_datapoint()
    # inspect_dataset_composition()
    # distribution = inspect_compiler_opt_distribution()
    # records = inspect_prefix_distribution()
    # groups = inspect_function_groups()
    inspect_asm_structure()


if __name__ == "__main__":
    main()
