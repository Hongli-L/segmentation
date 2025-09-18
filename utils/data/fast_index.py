import os
import re
from collections import defaultdict
from typing import Dict, List, Iterable
from tqdm import tqdm


_TOKEN_PATTERN = re.compile(r"(\d+_\d+_\d+)")


def extract_tokens_from_text(text: str) -> List[str]:
    """Extract all x_y_z tokens from a string."""
    return _TOKEN_PATTERN.findall(text)


class FastMaskIndex:
    """Index mask files by x_y_z token for O(1) lookup.

    Builds a dict: token -> list[file_paths]
    """

    def __init__(self, root_dir: str):
        self.root_dir = root_dir
        self.token_to_paths: Dict[str, List[str]] = defaultdict(list)

    def build(self) -> None:
        # Count files for tqdm (best-effort)
        total_files = 0
        for _, _, files in os.walk(self.root_dir):
            total_files += len(files)

        for current_root, _, files in tqdm(os.walk(self.root_dir), total=None, desc="Indexing masks (walk)"):
            for file_name in tqdm(files, leave=False, total=None, desc="Files"):
                token_matches = extract_tokens_from_text(file_name)
                if not token_matches:
                    continue
                full_path = os.path.join(current_root, file_name)
                # 若一名含多个token，全部索引
                for token in token_matches:
                    self.token_to_paths[token].append(full_path)

    def find_files(self, token: str) -> List[str]:
        return self.token_to_paths.get(token, [])


class FastTxtIndex:
    """Index a very large TXT by x_y_z token for O(1) lookups.

    Builds a dict: token -> list[full_line]
    If memory is tight, consider sharding or storing only relative paths instead of full lines.
    """

    def __init__(self, txt_path: str):
        self.txt_path = txt_path
        self.token_to_lines: Dict[str, List[str]] = defaultdict(list)

    def build(self) -> None:
        # Pre-count lines for progress bar (best-effort)
        try:
            with open(self.txt_path, 'r', encoding='utf-8') as f:
                total_lines = sum(1 for _ in f)
        except Exception:
            total_lines = None

        with open(self.txt_path, 'r', encoding='utf-8') as f:
            for line in tqdm(f, total=total_lines, desc="Indexing TXT", unit="line"):
                if not line:
                    continue
                tokens = extract_tokens_from_text(line)
                if not tokens:
                    continue
                # 若一行含多个token，全部索引（与包含子串语义一致）
                for token in tokens:
                    self.token_to_lines[token].append(line.rstrip('\n'))

    def search(self, token: str) -> List[str]:
        return self.token_to_lines.get(token, [])


def stream_filter_txt(input_txt: str, keys: Iterable[str], output_txt: str) -> int:
    """Single-pass filter: write lines containing any token in keys to output_txt.

    Equivalent to using a set and regex findall, but exposed here for reuse.
    Returns number of matched lines written.
    """
    key_set = set(keys)
    matched = 0

    # Pre-count lines for progress bar (best-effort)
    try:
        with open(input_txt, 'r', encoding='utf-8') as f:
            total_lines = sum(1 for _ in f)
    except Exception:
        total_lines = None

    with open(input_txt, 'r', encoding='utf-8') as f_in, open(output_txt, 'w', encoding='utf-8') as f_out:
        for line in tqdm(f_in, total=total_lines, desc="Filtering TXT", unit="line"):
            tokens = extract_tokens_from_text(line)
            if not tokens:
                continue
            if any(token in key_set for token in tokens):
                f_out.write(line)
                matched += 1

    return matched



