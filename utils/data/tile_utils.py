import os
import re
from typing import Iterable, List, Set


def get_tile_ids(folder_path: str) -> List[str]:
    """
    Walk a folder tree to collect tile ids from .png files with layout .../<z>/<x>/<y>.png

    Returns a list of ids formatted as "x_y_z".
    """
    tile_list: List[str] = []
    pattern = r".*/(\d+)/(\d+)/(\d+)\\.png$"

    for root, dirs, files in os.walk(folder_path):
        for file_name in files:
            if file_name.endswith(".png"):
                full_path = os.path.join(root, file_name)
                match = re.search(pattern, full_path)
                if match:
                    z, x, y = match.groups()
                    tile_list.append(f"{x}_{y}_{z}")

    return tile_list


def _ensure_set(values: Iterable[str]) -> Set[str]:
    if isinstance(values, set):
        return values  # type: ignore[return-value]
    return set(values)


def filter_file_by_tile_ids(
    input_file: str,
    output_file: str,
    tile_ids: Iterable[str],
) -> int:
    """
    Write out only the lines from input_file that contain a tile id present in tile_ids.

    This is optimized by:
    - Converting tile_ids to a set for O(1) membership checks
    - Extracting the first pattern "digits_digits_digits" in each line and checking membership

    Returns the number of matching lines written.
    """
    tile_id_set = _ensure_set(tile_ids)

    # Pre-compile: find a tile id like 12345_67890_18
    tile_re = re.compile(r"(\d+_\d+_\d+)")

    num_written = 0
    with open(input_file, "r", encoding="utf-8") as f_in, open(
        output_file, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            match = tile_re.search(line)
            if not match:
                continue
            tile_id = match.group(1)
            if tile_id in tile_id_set:
                f_out.write(line)
                num_written += 1

    return num_written


def filter_lines_by_substring_set(
    input_file: str,
    output_file: str,
    substrings: Iterable[str],
) -> int:
    """
    Fallback method if lines may contain multiple ids or a different format.
    Uses a compiled alternation regex of the substrings for a single pass over the file.
    This is typically much faster than nested Python loops.
    """
    substr_set = _ensure_set(substrings)
    if not substr_set:
        # Create/overwrite to empty
        open(output_file, "w", encoding="utf-8").close()
        return 0

    # Escape each substring to avoid regex meta issues, then join with |
    pattern = "|".join(re.escape(s) for s in substr_set)
    fast_re = re.compile(pattern)

    num_written = 0
    with open(input_file, "r", encoding="utf-8") as f_in, open(
        output_file, "w", encoding="utf-8"
    ) as f_out:
        for line in f_in:
            if fast_re.search(line):
                f_out.write(line)
                num_written += 1

    return num_written


__all__ = [
    "get_tile_ids",
    "filter_file_by_tile_ids",
    "filter_lines_by_substring_set",
]




