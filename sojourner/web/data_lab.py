"""Sojourner Data Lab — local, dependency-free data cleaning & analysis.

Supports CSV / TSV / JSON / JSONL / Excel (.xlsx, .xlsm) / Python & code files.
Excel is read with ``zipfile`` + ``xml.etree`` (no openpyxl needed), so the whole
module works on a plain Python install.  All uploads stay on this machine; no
third-party service or model token is ever contacted.

Security model for ``run_python``:
    AST allow-list + restricted builtins + isolated subprocess + wall-clock
    timeout + private working directory + a memory ceiling (RLIMIT_AS on POSIX,
    a Win32 Job Object on Windows).  It is a convenience sandbox for local,
    trusted deployments, NOT a hardened multi-tenant boundary.  On public
    hosts code execution is disabled unless SOJOURNER_DATA_CODE=1.
"""

from __future__ import annotations

import ast
import csv
import io
import json
import math
import os
import re
import statistics
import subprocess
import sys
import tempfile
import threading
import time
import uuid
import xml.etree.ElementTree as ET
import zipfile
from collections import Counter
from datetime import datetime
from pathlib import Path

HERE = Path(__file__).resolve().parent
DATA_DIR = HERE / "data" / "datasets"
MAX_FILE_BYTES = 10 * 1024 * 1024
MAX_ROWS = 20000
MAX_COLS = 100
MAX_PREVIEW_ROWS = 200
MAX_CODE_CHARS = 20000
MAX_RESULT_ROWS = 2000
CODE_TIMEOUT = 10
# Subprocess memory ceiling (MiB). POSIX uses RLIMIT_AS; Windows uses a Win32
# Job Object via ctypes. Caps runaway allocations (e.g. [0] * 10**9) so a bad
# user script cannot exhaust the host and take down the whole service.
CODE_MEMORY_MIB = 512

TABLE_SUFFIXES = frozenset((".csv", ".tsv", ".txt", ".json", ".jsonl", ".ndjson", ".xlsx", ".xlsm"))
CODE_SUFFIXES = frozenset((".py", ".js", ".ts", ".tsx", ".jsx", ".md", ".sql", ".sh", ".log", ".yml", ".yaml"))
ALLOWED_IMPORTS = frozenset((
    "math", "statistics", "csv", "json", "re", "collections", "itertools",
    "functools", "datetime", "decimal", "random", "string", "pandas", "numpy",
))
FORBIDDEN_NAMES = frozenset((
    "open", "exec", "eval", "compile", "input", "breakpoint", "globals",
    "locals", "vars", "help", "exit", "quit", "license", "credits",
    # Reflection / import escapes. The runtime sandbox already blocks these
    # (guarded_import + a restricted builtins dict), but the static validator
    # must agree so that ``validate_code`` as a standalone gate does not give a
    # false "clean" verdict on code that the runtime would then reject.
    "__import__", "getattr", "setattr", "delattr", "memoryview",
    # The runtime pins env["__builtins__"] to the restricted dict, so this name
    # is no longer a hole; rejecting it statically keeps validate_code as a
    # standalone gate from issuing a false "clean" verdict on an escape attempt.
    "__builtins__",
))


class DataError(ValueError):
    """User-facing data validation error."""


# ---------------------------------------------------------------------------
# Parsing helpers
# ---------------------------------------------------------------------------

def _decode(raw: bytes) -> str:
    for enc in ("utf-8-sig", "utf-8", "gb18030", "cp1252", "latin-1"):
        try:
            return raw.decode(enc)
        except UnicodeDecodeError:
            continue
    # Unreachable: latin-1 decodes every byte sequence, so this branch is a
    # defensive guard only. It documents that _decode can only fail on a truly
    # pathological input, never on ordinary files.
    raise DataError("无法识别文件编码，请另存为 UTF-8 CSV 或 XLSX")


def _clean_headers(headers: list[str]) -> list[str]:
    out, seen = [], {}
    for i, h in enumerate(headers):
        name = str(h or "").strip() or f"列{i + 1}"
        if name in seen:
            seen[name] += 1
            name = f"{name}_{seen[name]}"
        else:
            seen[name] = 1
        out.append(name[:80])
    return out[:MAX_COLS]


def _flatten(value):
    if isinstance(value, (dict, list)):
        return json.dumps(value, ensure_ascii=False, default=str)
    if value is None:
        return ""
    return str(value)


def _rows_from_dicts(items: list[dict]) -> dict:
    if not items:
        return {"columns": [], "rows": [], "truncated": False}
    cols = []
    for item in items[:200]:
        if isinstance(item, dict):
            for k in item:
                if k not in cols:
                    cols.append(str(k))
    cols = _clean_headers(cols)
    rows = [{c: _flatten(item.get(c, "")) for c in cols}
            for item in items[:MAX_ROWS] if isinstance(item, dict)]
    return {"columns": cols, "rows": rows, "truncated": len(items) > MAX_ROWS}


def _parse_delimited(text: str, suffix: str) -> dict:
    sample = text[:8192]
    delimiter = "\t" if suffix == ".tsv" else ","
    try:
        delimiter = csv.Sniffer().sniff(sample, delimiters=",;\t|").delimiter
    except csv.Error:
        pass
    reader = csv.reader(io.StringIO(text), delimiter=delimiter)
    try:
        header = next(reader)
    except StopIteration:
        raise DataError("文件为空") from None
    if not any(str(c).strip() for c in header):
        raise DataError("缺少表头")
    columns = _clean_headers(header)
    rows = []
    for line in reader:
        if not any(str(c).strip() for c in line):
            continue
        if len(rows) >= MAX_ROWS:
            return {"columns": columns, "rows": rows, "truncated": True}
        rows.append({c: str(line[i]).strip() if i < len(line) else "" for i, c in enumerate(columns)})
    return {"columns": columns, "rows": rows, "truncated": False}


def _parse_json(text: str) -> dict:
    try:
        obj = json.loads(text)
    except ValueError as exc:
        raise DataError(f"JSON 解析失败：{exc}") from exc
    if isinstance(obj, list):
        items = obj
    elif isinstance(obj, dict):
        items = next((obj[k] for k in ("data", "rows", "records", "items") if isinstance(obj.get(k), list)), [obj])
    else:
        items = [{"value": obj}]
    if any(not isinstance(x, dict) for x in items):
        raise DataError("JSON 数组元素必须是对象（键/值对）")
    return _rows_from_dicts(items)


def _parse_jsonl(text: str) -> dict:
    items = []
    for line in text.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            obj = json.loads(line)
        except ValueError as exc:
            raise DataError(f"JSONL 第 {len(items) + 1} 行解析失败：{exc}") from exc
        if not isinstance(obj, dict):
            raise DataError("JSONL 每行必须是 JSON 对象")
        items.append(obj)
    return _rows_from_dicts(items)


def _col_index(ref: str) -> int:
    m = re.match(r"^([A-Z]+)", ref or "")
    if not m:
        return 0
    idx = 0
    for ch in m.group(1):
        idx = idx * 26 + (ord(ch) - ord("A") + 1)
    return idx - 1


def _xlsx_sheets(raw: bytes) -> dict:
    """Pure-stdlib .xlsx reader: returns {sheet_name: parsed_table}."""
    ns = {"m": "http://schemas.openxmlformats.org/spreadsheetml/2006/main",
          "r": "http://schemas.openxmlformats.org/officeDocument/2006/relationships"}
    try:
        with zipfile.ZipFile(io.BytesIO(raw)) as zf:
            names = set(zf.namelist())
            shared = []
            if "xl/sharedStrings.xml" in names:
                root = ET.fromstring(zf.read("xl/sharedStrings.xml"))
                for si in root.findall("m:si", ns):
                    shared.append("".join(t.text or "" for t in si.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")))

            rels = {}
            if "xl/_rels/workbook.xml.rels" in names:
                rroot = ET.fromstring(zf.read("xl/_rels/workbook.xml.rels"))
                for rel in rroot:
                    rels[rel.attrib.get("Id", "")] = rel.attrib.get("Target", "")
            wb = ET.fromstring(zf.read("xl/workbook.xml"))
            sheets = {}
            for sh in wb.findall(".//m:sheets/m:sheet", ns):
                title = sh.attrib.get("name", "Sheet")
                target = rels.get(sh.attrib.get("{http://schemas.openxmlformats.org/officeDocument/2006/relationships}id", ""), "")
                target = target.lstrip("/")
                if not target.startswith("xl/"):
                    target = "xl/" + target
                if target not in names:
                    continue
                sheets[title] = _parse_sheet_xml(zf.read(target), shared, ns)
            if not sheets:
                raise DataError("XLSX 内未找到可读取的工作表")
            return sheets
    except zipfile.BadZipFile as exc:
        raise DataError("XLSX 文件损坏或不是有效的 Excel 压缩包") from exc
    except ET.ParseError as exc:
        raise DataError(f"XLSX XML 解析失败：{exc}") from exc


def _parse_sheet_xml(xml_bytes: bytes, shared: list[str], ns: dict) -> dict:
    root = ET.fromstring(xml_bytes)
    raw_rows = []
    truncated = False
    for row in root.findall(".//m:sheetData/m:row", ns):
        if len(raw_rows) >= MAX_ROWS:
            truncated = True
            break
        cells = {}
        for c in row.findall("m:c", ns):
            idx = _col_index(c.attrib.get("r", ""))
            if idx >= MAX_COLS:
                continue
            ctype = c.attrib.get("t", "")
            v = c.find("m:v", ns)
            if ctype == "inlineStr":
                is_el = c.find("m:is", ns)
                text = "".join(t.text or "" for t in is_el.iter("{http://schemas.openxmlformats.org/spreadsheetml/2006/main}t")) if is_el is not None else ""
            elif v is None or v.text is None:
                text = ""
            elif ctype == "s":
                try:
                    text = shared[int(v.text)]
                except (ValueError, IndexError):
                    text = ""
            elif ctype == "b":
                text = "TRUE" if v.text == "1" else "FALSE"
            else:
                text = v.text
            cells[idx] = text
        if cells:
            raw_rows.append(cells)
    if not raw_rows:
        return {"columns": [], "rows": [], "truncated": truncated}
    header_idx = max(raw_rows[0]) if raw_rows[0] else 0
    header = [raw_rows[0].get(i, "") for i in range(header_idx + 1)]
    columns = _clean_headers(header)
    rows = []
    for cells in raw_rows[1:]:
        rows.append({c: str(cells.get(i, "") or "") for i, c in enumerate(columns)})
    return {"columns": columns, "rows": rows, "truncated": truncated}


def _python_outline(code: str) -> dict:
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return {"syntax_ok": False, "syntax_error": f"第 {exc.lineno or 1} 行：{exc.msg}"}
    functions, classes, imports = [], [], []
    for node in ast.walk(tree):
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            functions.append(node.name)
        elif isinstance(node, ast.ClassDef):
            classes.append(node.name)
        elif isinstance(node, ast.Import):
            imports.extend(a.name for a in node.names)
        elif isinstance(node, ast.ImportFrom):
            imports.append(node.module or "")
    return {"syntax_ok": True, "functions": functions[:30], "classes": classes[:30],
            "imports": sorted(set(imports))[:30], "line_count": len(code.splitlines())}


def parse_upload(name: str, raw: bytes) -> dict:
    """Return a normalized record ready to persist."""
    if not raw:
        raise DataError("上传文件为空")
    if len(raw) > MAX_FILE_BYTES:
        raise DataError(f"文件超过 {MAX_FILE_BYTES // (1024 * 1024)}MB 限制")
    name = Path(name or "untitled").name[:120]
    suffix = Path(name).suffix.lower()
    if suffix in (".xls", ".xlsb", ".ods"):
        raise DataError("暂不支持旧版 .xls/.xlsb/.ods，请在 Excel 中另存为 .xlsx 或 .csv")
    if suffix in TABLE_SUFFIXES:
        text = _decode(raw)
        if suffix in (".xlsx", ".xlsm"):
            sheets = _xlsx_sheets(raw)
            first_name = next(iter(sheets))
            table = sheets[first_name]
            return {"name": name, "kind": "table", "suffix": suffix, "size": len(raw),
                    "columns": table["columns"], "rows": table["rows"],
                    "truncated": table["truncated"], "sheets": sheets}
        if suffix in (".json",):
            table = _parse_json(text)
        elif suffix in (".jsonl", ".ndjson"):
            table = _parse_jsonl(text)
        elif suffix == ".txt":
            # Plain text: try delimited table, else treat as code/text artifact
            try:
                table = _parse_delimited(text, ".csv")
            except DataError:
                return _code_record(name, suffix, raw, text)
        else:
            table = _parse_delimited(text, suffix)
        return {"name": name, "kind": "table", "suffix": suffix, "size": len(raw),
                "columns": table["columns"], "rows": table["rows"],
                "truncated": table["truncated"], "sheets": {name: table}}
    return _code_record(name, suffix or ".txt", raw, _decode(raw))


def _code_record(name: str, suffix: str, raw: bytes, text: str) -> dict:
    outline = _python_outline(text) if suffix == ".py" else {"syntax_ok": None, "line_count": len(text.splitlines())}
    return {"name": name, "kind": "code", "suffix": suffix, "size": len(raw),
            "content": text[:MAX_CODE_CHARS], "outline": outline,
            "columns": [], "rows": [], "truncated": len(text) > MAX_CODE_CHARS, "sheets": {}}


# ---------------------------------------------------------------------------
# Type inference & numeric helpers
# ---------------------------------------------------------------------------

DATE_RE = re.compile(r"^\d{4}[-/]\d{1,2}[-/]\d{1,2}(?:[ T]\d{1,2}:\d{2}(?::\d{2})?)?$")
BOOL_VALUES = frozenset(("true", "false", "yes", "no", "是", "否"))


def to_number(value):
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        return float(value) if math.isfinite(float(value)) else None
    s = str(value).strip().replace(",", "").replace(" ", "")
    if not s:
        return None
    # A trailing '%' marks a percentage: strip it and scale by 1/100 so that
    # "50%" parses as 0.5 rather than the literal integer 50.
    is_pct = s.endswith("%")
    s = s.rstrip("%").lstrip("¥$€£")
    if not s:
        return None
    try:
        n = float(s)
    except ValueError:
        return None
    if is_pct:
        n /= 100.0
    return n if math.isfinite(n) else None


def infer_type(values: list[str]) -> str:
    present = [str(v).strip() for v in values if str(v).strip() != ""]
    if not present:
        return "empty"
    lower = {v.lower() for v in present}
    if lower <= BOOL_VALUES:
        return "boolean"
    nums = [to_number(v) for v in present]
    if all(n is not None for n in nums):
        return "integer" if all(float(n).is_integer() for n in nums) else "number"
    if all(DATE_RE.match(v) for v in present):
        return "date"
    return "string"


def _quantile(sorted_vals: list[float], q: float) -> float:
    if not sorted_vals:
        return 0.0
    pos = (len(sorted_vals) - 1) * q
    lo, hi = int(math.floor(pos)), int(math.ceil(pos))
    return sorted_vals[lo] + (sorted_vals[hi] - sorted_vals[lo]) * (pos - lo)


def _round(v, n: int = 4):
    if v is None or not math.isfinite(float(v)):
        return None
    return round(float(v), n)


def _pearson(xs: list[float], ys: list[float]) -> float | None:
    n = len(xs)
    if n < 3 or len(ys) != n:
        # An unequal pair is a data bug; zip() would silently truncate and
        # report a correlation over the wrong subset, so bail out instead.
        return None
    mx, my = sum(xs) / n, sum(ys) / n
    vx = sum((x - mx) ** 2 for x in xs)
    vy = sum((y - my) ** 2 for y in ys)
    if vx <= 0 or vy <= 0:
        return None
    return sum((x - mx) * (y - my) for x, y in zip(xs, ys, strict=True)) / math.sqrt(vx * vy)


# ---------------------------------------------------------------------------
# Cleaning / transformation operators
# ---------------------------------------------------------------------------

OPS = frozenset((
    "drop_empty_rows", "drop_missing", "fill_missing", "dedupe", "trim",
    "rename", "select", "drop_columns", "filter", "sort", "type_cast",
    "normalize", "clip_outliers", "sample",
))


def _truthy_filter(value: str, op: str, target: str) -> bool:
    s = str(value).strip()
    t = str(target).strip()
    if op == "empty":
        return s == ""
    if op == "not_empty":
        return s != ""
    if op == "eq":
        return s.lower() == t.lower()
    if op == "ne":
        return s.lower() != t.lower()
    if op == "contains":
        return t.lower() in s.lower()
    if op == "startswith":
        return s.lower().startswith(t.lower())
    if op in ("gt", "gte", "lt", "lte"):
        a, b = to_number(s), to_number(t)
        if a is None or b is None:
            return False
        return {"gt": a > b, "gte": a >= b, "lt": a < b, "lte": a <= b}[op]
    raise DataError(f"不支持的筛选条件：{op}")


def apply_ops(columns: list[str], rows: list[dict], ops: list[dict]) -> tuple[list[str], list[dict], list[str]]:
    """Apply a sequence of cleaning operators; never mutates input rows."""
    cols = list(columns)
    data = [dict(r) for r in rows]
    log = []
    for op in ops:
        if not isinstance(op, dict) or op.get("op") not in OPS:
            raise DataError(f"未知清洗算子：{op}")
        kind = op["op"]
        col = str(op.get("column") or "")
        before = len(data)
        if kind == "drop_empty_rows":
            data = [r for r in data if any(str(r.get(c, "")).strip() for c in cols)]
            log.append(f"删除全空行 {before - len(data)} 行")
        elif kind == "drop_missing":
            targets = op.get("columns") or ([col] if col else [])
            if not targets or any(c not in cols for c in targets):
                raise DataError("drop_missing 需要有效的列名")
            data = [r for r in data if all(str(r.get(c, "")).strip() for c in targets)]
            log.append(f"删除缺失行 {before - len(data)} 行（{', '.join(targets)}）")
        elif kind == "fill_missing":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            mode = str(op.get("mode") or "constant")
            vals = [to_number(r.get(col)) for r in data]
            nums = [v for v in vals if v is not None]
            fill = str(op.get("value") or "")
            if mode == "mean" and nums:
                fill = str(_round(sum(nums) / len(nums)))
            elif mode == "median" and nums:
                fill = str(_round(statistics.median(nums)))
            elif mode == "mode":
                counts = Counter(str(r.get(col, "")).strip() for r in data if str(r.get(col, "")).strip())
                fill = counts.most_common(1)[0][0] if counts else ""
            elif mode == "forward":
                last = ""
                for r in data:
                    cur = str(r.get(col, "")).strip()
                    if cur:
                        last = cur
                    else:
                        r[col] = last
                log.append(f"前向填充「{col}」")
                continue
            n = 0
            for r in data:
                if not str(r.get(col, "")).strip():
                    r[col] = fill
                    n += 1
            log.append(f"填充「{col}」缺失 {n} 处（{mode}）")
        elif kind == "dedupe":
            subset = op.get("columns") or cols
            if any(c not in cols for c in subset):
                raise DataError("dedupe 指定了不存在的列")
            seen, out = set(), []
            for r in data:
                key = tuple(str(r.get(c, "")).strip() for c in subset)
                if key not in seen:
                    seen.add(key)
                    out.append(r)
            data = out
            log.append(f"去重 {before - len(data)} 行")
        elif kind == "trim":
            for r in data:
                for c in cols:
                    r[c] = str(r.get(c, "")).strip()
            log.append("清理首尾空白")
        elif kind == "rename":
            mapping = op.get("mapping") or {}
            if not isinstance(mapping, dict):
                raise DataError("rename 需要 mapping 对象")
            # Map each *current* column name to its new name. Using the original
            # ``columns`` here was wrong: after an earlier select/drop_columns the
            # current ``cols`` is a subset, and zip(columns, cols) mis-aligned the
            # two lists — dropping values and writing the wrong column's data into
            # the renamed slot. Renaming must key off ``cols`` itself.
            old_cols = list(cols)
            cols = _clean_headers([str(mapping.get(c, c))[:80] for c in cols])
            # old_cols and cols are both derived from the same ``cols`` list, so
            # they are guaranteed equal length; strict=True turns any future
            # mis-alignment (the class of bug this rename path already hit once)
            # into a loud ValueError instead of silently dropping values.
            data = [{new: r.get(old, "") for old, new in zip(old_cols, cols, strict=True)} for r in data]
            log.append(f"重命名 {len(mapping)} 列")
        elif kind == "select":
            keep = [c for c in (op.get("columns") or []) if c in cols]
            if not keep:
                raise DataError("select 至少需要一列")
            cols = keep
            data = [{c: r.get(c, "") for c in cols} for r in data]
            log.append(f"保留 {len(cols)} 列")
        elif kind == "drop_columns":
            remove = set(op.get("columns") or ([col] if col else []))
            if not remove - set(cols) and len(remove) < len(cols):
                cols = [c for c in cols if c not in remove]
                data = [{c: r.get(c, "") for c in cols} for r in data]
                log.append(f"删除 {len(remove)} 列")
            else:
                raise DataError("drop_columns 参数无效（不能删除全部列或指定不存在的列）")
        elif kind == "filter":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            fop = str(op.get("condition") or op.get("cmp") or "eq")
            data = [r for r in data if _truthy_filter(r.get(col, ""), fop, str(op.get("value") or ""))]
            log.append(f"按「{col} {fop} {op.get('value', '')}」筛选，保留 {len(data)} 行")
        elif kind == "sort":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            desc = bool(op.get("desc", False))
            numeric = op.get("numeric") == "auto" or op.get("numeric") is True
            if numeric and infer_type([r.get(col, "") for r in data]) in ("number", "integer"):
                data.sort(key=lambda r: (to_number(r.get(col)) is None, to_number(r.get(col)) or 0.0), reverse=desc)
            else:
                data.sort(key=lambda r: str(r.get(col, "")), reverse=desc)
            log.append(f"按「{col}」{'降序' if desc else '升序'}排序")
        elif kind == "type_cast":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            target = str(op.get("type") or "string")
            for r in data:
                v = str(r.get(col, "")).strip()
                if target in ("number", "float", "integer", "int"):
                    n = to_number(v)
                    r[col] = "" if n is None else (str(int(n)) if target in ("integer", "int") else str(_round(n, 6)))
                elif target == "string":
                    r[col] = v
                elif target == "boolean":
                    r[col] = "TRUE" if v.lower() in ("true", "yes", "1", "是") else "FALSE"
                else:
                    raise DataError(f"不支持的目标类型：{target}")
            log.append(f"「{col}」类型转换 -> {target}")
        elif kind == "normalize":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            nums = [to_number(r.get(col)) for r in data]
            valid = [n for n in nums if n is not None]
            if not valid:
                raise DataError(f"「{col}」没有可归一化的数值")
            mode = str(op.get("mode") or "minmax")
            if mode == "minmax":
                lo, hi = min(valid), max(valid)
                span = hi - lo
                for r, n in zip(data, nums, strict=True):
                    r[col] = "" if n is None else str(_round((n - lo) / span if span else 0.0))
            else:
                mean = sum(valid) / len(valid)
                std = statistics.pstdev(valid)
                for r, n in zip(data, nums, strict=True):
                    r[col] = "" if n is None or std == 0 else str(_round((n - mean) / std))
            log.append(f"「{col}」{mode} 归一化")
        elif kind == "clip_outliers":
            if col not in cols:
                raise DataError(f"列不存在：{col}")
            nums = [to_number(r.get(col)) for r in data]
            valid = sorted(n for n in nums if n is not None)
            if len(valid) < 2:
                raise DataError("样本不足，无法计算 IQR 异常值边界")
            factor = float(op.get("factor") or 1.5)
            q1, q3 = _quantile(valid, 0.25), _quantile(valid, 0.75)
            iqr = q3 - q1
            lo, hi = q1 - factor * iqr, q3 + factor * iqr
            n = 0
            for r, v in zip(data, nums, strict=True):
                if v is not None and (v < lo or v > hi):
                    r[col] = str(_round(lo if v < lo else hi, 6))
                    n += 1
            log.append(f"「{col}」IQR 缩尾处理 {n} 个异常值 [{_round(lo)}, {_round(hi)}]")
        elif kind == "sample":
            n = max(1, min(int(op.get("n") or 100), len(data) or 1))
            seed = op.get("seed")
            if seed is not None:
                import random
                random.Random(int(seed)).shuffle(data)
            else:
                data = list(reversed(data))
            data = data[:n]
            log.append(f"抽样 {len(data)} 行")
    if not cols:
        raise DataError("结果至少需要一列")
    return cols, data, log


def standard_clean_ops(columns: list[str], rows: list[dict]) -> list[dict]:
    """Build a sensible one-click cleaning recipe from the data itself."""
    ops = [{"op": "trim"}, {"op": "drop_empty_rows"}, {"op": "dedupe"}]
    for col in columns[:15]:
        t = infer_type([r.get(col, "") for r in rows[:2000]])
        if t in ("number", "integer"):
            ops.append({"op": "fill_missing", "column": col, "mode": "median"})
    return ops


# ---------------------------------------------------------------------------
# Analysis
# ---------------------------------------------------------------------------

def analyze(columns: list[str], rows: list[dict],
            group_by: str = "", agg: str = "count", value_col: str = "",
            hist_col: str = "", bins: int = 8) -> dict:
    n = len(rows)
    total_cells = n * max(1, len(columns))
    missing_cells = sum(1 for r in rows for c in columns if not str(r.get(c, "")).strip())
    dup_count = n - len({tuple(str(r.get(c, "")).strip() for c in columns) for r in rows})

    col_stats = []
    numeric_cols = []
    for col in columns:
        vals = [str(r.get(col, "")).strip() for r in rows]
        present = [v for v in vals if v]
        typ = infer_type(vals)
        counts = Counter(present)
        nums = sorted(v for v in (to_number(x) for x in present) if v is not None)
        stat = {
            "name": col, "type": typ, "non_null": len(present),
            "missing": n - len(present),
            "missing_pct": _round((n - len(present)) / n * 100, 1) if n else 0.0,
            "unique": len(counts),
            "top_values": [{"value": k, "count": v} for k, v in counts.most_common(5)],
        }
        if typ in ("number", "integer") and nums:
            q1, q3 = _quantile(nums, 0.25), _quantile(nums, 0.75)
            iqr = q3 - q1
            outliers = sum(1 for v in nums if v < q1 - 1.5 * iqr or v > q3 + 1.5 * iqr)
            stat.update({
                "min": _round(nums[0]), "max": _round(nums[-1]),
                "mean": _round(sum(nums) / len(nums)), "median": _round(statistics.median(nums)),
                "std": _round(statistics.pstdev(nums)) if len(nums) > 1 else 0.0,
                "q1": _round(q1), "q3": _round(q3), "sum": _round(sum(nums)),
                "outliers": outliers,
            })
            numeric_cols.append(col)
        elif typ == "string" and present:
            stat.update({
                "min_len": min(len(v) for v in present),
                "max_len": max(len(v) for v in present),
                "avg_len": _round(sum(len(v) for v in present) / len(present), 1),
            })
        col_stats.append(stat)

    # Correlations (only for numeric columns, sampled for speed)
    corr_pairs = []
    sample = rows[:5000]
    for i, a in enumerate(numeric_cols[:15]):
        for b in numeric_cols[i + 1:15]:
            pairs = [(to_number(r.get(a)), to_number(r.get(b))) for r in sample]
            pairs = [(x, y) for x, y in pairs if x is not None and y is not None]
            r_val = _pearson([x for x, _ in pairs], [y for _, y in pairs])
            if r_val is not None:
                corr_pairs.append({"a": a, "b": b, "r": _round(r_val, 3)})
    corr_pairs.sort(key=lambda x: abs(x["r"]), reverse=True)

    # Group-by aggregation
    grouped = None
    if group_by and group_by in columns and agg in ("count", "sum", "mean", "min", "max", "median"):
        buckets = {}
        for r in rows:
            key = str(r.get(group_by, "")).strip() or "(空)"
            buckets.setdefault(key, []).append(r)
        out = []
        for key, group in sorted(buckets.items(), key=lambda kv: -len(kv[1]))[:50]:
            rec = {group_by: key, "count": len(group)}
            if value_col and value_col in columns and agg != "count":
                nums = [v for v in (to_number(r.get(value_col)) for r in group) if v is not None]
                if nums:
                    rec[f"{agg}_{value_col}"] = _round({
                        "sum": sum(nums), "mean": sum(nums) / len(nums),
                        "min": min(nums), "max": max(nums), "median": statistics.median(nums),
                    }[agg])
                else:
                    rec[f"{agg}_{value_col}"] = None
            out.append(rec)
        grouped = {"by": group_by, "agg": agg, "value": value_col, "rows": out,
                   "columns": list(out[0].keys()) if out else [group_by, "count"]}

    # Histogram / category distribution
    histogram = None
    if hist_col and hist_col in columns:
        if infer_type([r.get(hist_col, "") for r in rows]) in ("number", "integer"):
            nums = [v for v in (to_number(r.get(hist_col)) for r in rows) if v is not None]
            if nums:
                lo, hi = min(nums), max(nums)
                k = max(2, min(int(bins or 8), 30))
                span = (hi - lo) / k or 1
                counts = [0] * k
                for v in nums:
                    idx = min(k - 1, int((v - lo) / span))
                    counts[idx] += 1
                histogram = {"type": "numeric", "column": hist_col, "bins": [
                    {"label": f"{_round(lo + i * span, 2)}~{_round(lo + (i + 1) * span, 2)}", "count": counts[i]}
                    for i in range(k)]}
        else:
            counts = Counter(str(r.get(hist_col, "")).strip() or "(空)" for r in rows).most_common(12)
            histogram = {"type": "category", "column": hist_col,
                         "bins": [{"label": k, "count": v} for k, v in counts]}

    # Data quality issues and deterministic Chinese insights
    issues = []
    for s in col_stats:
        if s["missing_pct"] >= 20:
            issues.append({"level": "warn", "text": f"「{s['name']}」缺失率 {s['missing_pct']}%，建议填充或删除缺失行"})
        if s["unique"] == 1 and n > 1:
            issues.append({"level": "info", "text": f"「{s['name']}」为常量列，对分析无贡献，可考虑删除"})
        if s.get("outliers", 0) > 0:
            issues.append({"level": "info", "text": f"「{s['name']}」检测到 {s['outliers']} 个 IQR 异常值，可做缩尾或单独核查"})
        if s["type"] == "string" and s["non_null"] and any(
                to_number(x["value"]) is not None for x in s["top_values"]):
            issues.append({"level": "info", "text": f"「{s['name']}」混有数字与文本，可能需要类型转换"})
    if dup_count:
        issues.append({"level": "warn", "text": f"存在 {dup_count} 行完全重复记录，建议去重"})

    insights = [f"共 {n} 行、{len(columns)} 列，完整单元格占比 {_round((1 - missing_cells / max(1, total_cells)) * 100, 1)}%。"]
    if numeric_cols:
        first = next(s for s in col_stats if s["name"] == numeric_cols[0])
        insights.append(f"数值列「{first['name']}」均值 {first.get('mean')}，中位数 {first.get('median')}，范围 {first.get('min')} ~ {first.get('max')}。")
    strong = [c for c in corr_pairs if abs(c["r"]) >= 0.6][:2]
    if strong:
        insights.append("强相关列对：" + "；".join(f"{c['a']} 与 {c['b']}（r={c['r']}）" for c in strong))
    if dup_count:
        insights.append(f"发现 {dup_count} 条重复行，可在「清洗处理」一键去重。")

    return {
        "overview": {"rows": n, "columns": len(columns), "missing_cells": missing_cells,
                     "missing_pct": _round(missing_cells / max(1, total_cells) * 100, 2),
                     "duplicate_rows": dup_count, "numeric_columns": len(numeric_cols)},
        "columns": col_stats,
        "correlations": corr_pairs[:20],
        "grouped": grouped,
        "histogram": histogram,
        "quality_issues": issues[:20],
        "insights": insights,
        "group_options": {"columns": columns, "numeric_columns": numeric_cols},
    }


# ---------------------------------------------------------------------------
# Restricted Python execution
# ---------------------------------------------------------------------------

def validate_code(code: str) -> str:
    """Return an error message if the code violates the allow-list, else ''."""
    if not isinstance(code, str) or not code.strip():
        return "代码不能为空"
    if len(code) > MAX_CODE_CHARS:
        return f"代码超过 {MAX_CODE_CHARS} 字符限制"
    if "\x00" in code:
        return "代码包含非法字符"
    try:
        tree = ast.parse(code)
    except SyntaxError as exc:
        return f"语法错误（第 {exc.lineno or 1} 行）：{exc.msg}"
    nodes = list(ast.walk(tree))
    if len(nodes) > 3000:
        return "代码过于复杂"
    for node in nodes:
        if isinstance(node, ast.Import):
            for a in node.names:
                if a.name.split(".")[0] not in ALLOWED_IMPORTS:
                    return f"不允许导入模块：{a.name}"
        elif isinstance(node, ast.ImportFrom):
            if (node.module or "").split(".")[0] not in ALLOWED_IMPORTS:
                return f"不允许导入模块：{node.module}"
        elif isinstance(node, ast.Name) and node.id in FORBIDDEN_NAMES:
            return f"不允许使用内置函数：{node.id}"
        elif isinstance(node, ast.Attribute) and node.attr.startswith("__"):
            if not (isinstance(node.value, ast.Name) and node.value.id == "df" and node.attr == "__len__"):
                return f"不允许访问属性：{node.attr}"
        elif isinstance(node, (ast.AsyncFunctionDef, ast.AsyncFor, ast.AsyncWith, ast.Await, ast.Yield, ast.YieldFrom)):
            return "不支持异步或生成器语法"
    return ""


RUNNER = r'''
import contextlib, io, json, sys, uuid
payload = json.loads(sys.stdin.read())
token = payload["token"]
rows, columns, code = payload["rows"], payload["columns"], payload["code"]
safe = {k: __builtins__[k] if isinstance(__builtins__, dict) else getattr(__builtins__, k)
        for k in ("abs","all","any","bool","bytes","chr","dict","enumerate","filter","float",
                  "format","frozenset","int","isinstance","len","list","map","max","min","ord",
                  "pow","print","range","repr","round","set","sorted","str","sum","tuple","type","zip")}
safe["__build_class__"] = __builtins__["__build_class__"] if isinstance(__builtins__, dict) else getattr(__builtins__, "__build_class__")
allowed = {}
for name in ("math","statistics","csv","json","re","collections","itertools","functools",
             "datetime","decimal","random","string","pandas","numpy"):
    try:
        allowed[name] = __import__(name)
    except ImportError:
        pass
def guarded_import(name, *a, **kw):
    root = name.split(".")[0]
    if root in allowed:
        return allowed[root]
    raise ImportError("import not allowed: " + name)
safe["__import__"] = guarded_import
try:
    import pandas as pd
except ImportError:
    pd = None
try:
    import numpy as np
except ImportError:
    np = None
env = dict(safe)
env.update(allowed)
env.update({"pd": pd, "np": np, "rows": rows, "columns": columns, "data": rows})
# Pin __builtins__ to the restricted dict. Without this, exec() auto-injects a
# FULL builtins module into globals (because "env" lacks the key), which would
# hand the sandboxed code open/eval/exec/__import__/getattr and nullify the
# whole allow-list. We bind the same restricted dict so a reference to
# __builtins__ inside user code resolves to only the safe subset.
env["__builtins__"] = dict(safe)
if pd is not None:
    env["df"] = pd.DataFrame(rows, columns=columns)
    for _col in columns:
        _nonempty = env["df"][_col].astype(str).str.strip().replace("", float("nan")).dropna()
        if len(_nonempty) == 0:
            continue
        _conv = pd.to_numeric(_nonempty, errors="coerce")
        if _conv.notna().sum() >= 0.8 * len(_nonempty):
            env["df"][_col] = pd.to_numeric(env["df"][_col], errors="coerce")
buf = io.StringIO()
error = ""
try:
    with contextlib.redirect_stdout(buf):
        exec(compile(code, "<sojourner-data-lab>", "exec"), env, env)
except Exception as exc:
    error = type(exc).__name__ + ": " + str(exc)
def clean(obj):
    if obj is None or isinstance(obj, (bool, int, str)):
        return obj
    if isinstance(obj, float):
        return obj if obj == obj and abs(obj) != float("inf") else None
    if isinstance(obj, dict):
        return {str(k): clean(v) for k, v in list(obj.items())[:100]}
    if isinstance(obj, (list, tuple)):
        return [clean(v) for v in list(obj)[:2000]]
    if pd is not None and isinstance(obj, pd.DataFrame):
        return clean(obj.head(2000).to_dict(orient="records"))
    if pd is not None and isinstance(obj, pd.Series):
        return clean(obj.head(2000).tolist())
    return str(obj)
out = {"stdout": buf.getvalue()[:60000], "error": error, "result": None, "result_kind": None}
if "result" in env and not error:
    out["result"] = clean(env["result"])
    out["result_kind"] = "records" if isinstance(out["result"], list) else ("mapping" if isinstance(out["result"], dict) else "scalar")
sys.stdout.write("@@" + token + "@@" + json.dumps(out, ensure_ascii=False, default=str))
'''


def _json_safe(obj):
    try:
        json.dumps(obj, allow_nan=False)
        return obj
    except (TypeError, ValueError):
        return None


def _windows_job_runner(memory_mib: int):
    """Build a Windows-only launcher that caps a child's memory via a Win32
    Job Object, using only the standard library (ctypes).

    ``subprocess.Popen`` rejects ``preexec_fn`` on Windows, so we start the child
    normally and immediately assign it to a Job Object carrying a
    JOB_OBJECT_LIMIT_PROCESS_MEMORY ceiling. There is a tiny race window before
    the assignment, but runaway allocations grow over time and the wall-clock
    timeout remains the backstop; this is strictly stronger than no limit at all.
    Returns a callable mirroring ``subprocess.run``'s relevant signature, or
    ``None`` on non-Windows / import failure (caller falls back to plain ``run``).
    """
    if os.name != "nt" or memory_mib <= 0:
        return None
    try:
        import ctypes
        from ctypes import wintypes
    except Exception:
        return None

    kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
    JOB_OBJECT_LIMIT_PROCESS_MEMORY = 0x00000100
    JobObjectExtendedLimitInformation = 9
    PROCESS_SET_QUOTA = 0x0100
    PROCESS_TERMINATE = 0x0001
    PROCESS_QUERY_LIMITED_INFORMATION = 0x1000

    class IO_COUNTERS(ctypes.Structure):
        _fields_ = [("ReadOperationCount", ctypes.c_uint64),
                    ("WriteOperationCount", ctypes.c_uint64),
                    ("OtherOperationCount", ctypes.c_uint64),
                    ("ReadTransferCount", ctypes.c_uint64),
                    ("WriteTransferCount", ctypes.c_uint64),
                    ("OtherTransferCount", ctypes.c_uint64)]

    class JOBOBJECT_BASIC_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [("PerProcessUserTimeLimit", ctypes.c_int64),
                    ("PerJobUserTimeLimit", ctypes.c_int64),
                    ("LimitFlags", wintypes.DWORD),
                    ("MinimumWorkingSetSize", ctypes.c_size_t),
                    ("MaximumWorkingSetSize", ctypes.c_size_t),
                    ("ActiveProcessLimit", wintypes.DWORD),
                    ("Affinity", ctypes.c_size_t),
                    ("PriorityClass", wintypes.DWORD),
                    ("SchedulingClass", wintypes.DWORD)]

    class JOBOBJECT_EXTENDED_LIMIT_INFORMATION(ctypes.Structure):
        _fields_ = [("BasicLimitInformation", JOBOBJECT_BASIC_LIMIT_INFORMATION),
                    ("IoInfo", IO_COUNTERS),
                    ("ProcessMemoryLimit", ctypes.c_size_t),
                    ("JobMemoryLimit", ctypes.c_size_t),
                    ("PeakProcessMemoryUsed", ctypes.c_size_t),
                    ("PeakJobMemoryUsed", ctypes.c_size_t)]

    def runner(args, input=None, capture_output=True, text=True, encoding="utf-8",
               errors="replace", cwd=None, env=None, timeout=None, **ignored):
        handle = kernel32.CreateJobObjectW(None, None)
        if not handle:
            return subprocess.run(args, input=input, capture_output=capture_output,
                                  text=text, encoding=encoding, errors=errors,
                                  cwd=cwd, env=env, timeout=timeout)
        info = JOBOBJECT_EXTENDED_LIMIT_INFORMATION()
        info.BasicLimitInformation.LimitFlags = JOB_OBJECT_LIMIT_PROCESS_MEMORY
        info.ProcessMemoryLimit = memory_mib * 1024 * 1024
        kernel32.SetInformationJobObject(
            handle, JobObjectExtendedLimitInformation, ctypes.byref(info), ctypes.sizeof(info))

        proc = subprocess.Popen(args, stdin=subprocess.PIPE if input is not None else None,
                                stdout=subprocess.PIPE, stderr=subprocess.PIPE,
                                cwd=cwd, env=env, text=text, encoding=encoding,
                                errors=errors)
        desired = PROCESS_SET_QUOTA | PROCESS_TERMINATE | PROCESS_QUERY_LIMITED_INFORMATION
        phandle = kernel32.OpenProcess(desired, False, proc.pid)
        if phandle:
            kernel32.AssignProcessToJobObject(handle, phandle)
            kernel32.CloseHandle(phandle)
        kernel32.CloseHandle(handle)
        try:
            out, err = proc.communicate(input=input, timeout=timeout)
        except subprocess.TimeoutExpired:
            proc.kill()
            out, err = proc.communicate()
            raise
        return subprocess.CompletedProcess(proc.args, proc.returncode, out, err)
    return runner


def run_python(code: str, columns: list[str], rows: list[dict],
               timeout: int = CODE_TIMEOUT, enabled: bool = True) -> dict:
    """Run user analysis code in a restricted, short-lived subprocess."""
    if not enabled:
        raise PermissionError("代码执行已禁用：如需在公开部署开启请设置 SOJOURNER_DATA_CODE=1")
    err = validate_code(code)
    if err:
        raise DataError(err)
    timeout = max(1, min(int(timeout or CODE_TIMEOUT), CODE_TIMEOUT))
    token = uuid.uuid4().hex
    payload = {"token": token, "code": code, "columns": columns,
               "rows": rows[:MAX_ROWS]}
    started = time.monotonic()
    try:
        with tempfile.TemporaryDirectory(prefix="soj_data_") as work:
            env = {"PATH": os.environ.get("PATH", ""), "PYTHONIOENCODING": "utf-8",
                   "PYTHONUTF8": "1", "TMPDIR": work, "TEMP": work, "TMP": work}
            if os.name == "nt":
                # Windows Python needs SYSTEMROOT to even start; carry it over.
                for key in ("SYSTEMROOT", "SystemRoot", "WINDIR"):
                    if key in os.environ:
                        env[key] = os.environ[key]
            preexec = None
            if hasattr(os, "setrlimit") and os.name != "nt":
                import resource
                mem_bytes = CODE_MEMORY_MIB * 1024 * 1024
                def preexec():
                    resource.setrlimit(resource.RLIMIT_CPU, (timeout + 1, timeout + 1))
                    resource.setrlimit(resource.RLIMIT_FSIZE, (8 * 1024 * 1024, 8 * 1024 * 1024))
                    # AS (address space) is the portable POSIX memory ceiling.
                    resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
            win_runner = _windows_job_runner(CODE_MEMORY_MIB) if os.name == "nt" else None
            if win_runner is not None:
                proc = win_runner(
                    [sys.executable, "-I", "-c", RUNNER],
                    input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    cwd=work, env=env, timeout=timeout + 1)
            else:
                proc = subprocess.run(
                    [sys.executable, "-I", "-c", RUNNER],
                    input=json.dumps(payload, ensure_ascii=False, allow_nan=False),
                    capture_output=True, text=True, encoding="utf-8", errors="replace",
                    cwd=work, env=env, timeout=timeout + 1, preexec_fn=preexec,
                )
    except subprocess.TimeoutExpired as exc:
        raise DataError(f"代码运行超过 {timeout} 秒，已终止") from exc
    marker = "@@" + token + "@@"
    stdout = proc.stdout or ""
    result = None
    result_kind = None
    error = ""
    printable = stdout
    if marker in stdout:
        printable, raw_json = stdout.rsplit(marker, 1)
        try:
            parsed = json.loads(raw_json)
            printable = parsed.get("stdout", "")
            error = parsed.get("error", "")
            result = _json_safe(parsed.get("result"))
            result_kind = parsed.get("result_kind")
        except ValueError:
            error = "结果序列化失败"
    if proc.returncode != 0 and not error:
        if proc.returncode < 0:
            # Killed by a signal (e.g. SIGKILL from the RLIMIT_AS ceiling on
            # POSIX, where a runaway allocation is terminated rather than
            # raising MemoryError). Surface it as a memory-limit failure so the
            # caller can tell the difference from a plain crash.
            error = f"进程被内存上限终止（signal {-proc.returncode}）"
        else:
            error = (proc.stderr or "").strip()[-800:] or f"进程退出码 {proc.returncode}"
    # Result as table when it is a list of uniform dicts
    table = None
    if isinstance(result, list) and result and all(isinstance(x, dict) for x in result):
        keys = []
        for item in result[:50]:
            for k in item:
                if k not in keys:
                    keys.append(str(k))
        keys = keys[:MAX_COLS]
        table = {"columns": keys, "rows": [{k: _flatten(item.get(k, "")) for k in keys} for item in result[:MAX_RESULT_ROWS]],
                 "truncated": len(result) > MAX_RESULT_ROWS}
    elif isinstance(result, dict):
        table = {"columns": ["key", "value"],
                 "rows": [{"key": str(k), "value": _flatten(v)} for k, v in list(result.items())[:MAX_RESULT_ROWS]],
                 "truncated": len(result) > MAX_RESULT_ROWS}
    return {"stdout": printable[-60000:], "stderr": (proc.stderr or "")[-1200:] if not error else "",
            "error": error, "result": result if table is None else None,
            "result_kind": result_kind, "table": table,
            "duration_ms": int((time.monotonic() - started) * 1000)}


# ---------------------------------------------------------------------------
# Persistent dataset store
# ---------------------------------------------------------------------------

class DatasetStore:
    """Thread-safe local JSON-file store for uploaded and derived datasets."""

    def __init__(self, root: Path | None = None):
        self.root = Path(root) if root else DATA_DIR
        self.root.mkdir(parents=True, exist_ok=True)
        self._lock = threading.RLock()

    def _path(self, did: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9_-]{1,64}", did):
            raise DataError("invalid dataset id")
        return self.root / f"{did}.json"

    def _meta(self, rec: dict) -> dict:
        return {k: rec.get(k) for k in ("id", "name", "kind", "suffix", "size", "created_at",
                                        "columns", "row_count", "truncated", "derived_from",
                                        "transform_log", "outline", "sheets_info")}

    def list(self) -> list[dict]:
        with self._lock:
            out = []
            for p in sorted(self.root.glob("*.json"), key=lambda x: x.stat().st_mtime, reverse=True):
                try:
                    rec = json.loads(p.read_text(encoding="utf-8"))
                    out.append(self._meta(rec))
                except (OSError, ValueError):
                    continue
            return out

    def get(self, did: str) -> dict | None:
        with self._lock:
            try:
                return json.loads(self._path(did).read_text(encoding="utf-8"))
            except (OSError, ValueError, DataError):
                return None

    def preview(self, did: str, limit: int = MAX_PREVIEW_ROWS, offset: int = 0) -> dict | None:
        rec = self.get(did)
        if rec is None:
            return None
        limit = max(1, min(int(limit), MAX_PREVIEW_ROWS))
        offset = max(0, int(offset))
        rows = rec.get("rows", [])[offset:offset + limit]
        return {"meta": self._meta(rec), "rows": rows, "offset": offset,
                "has_more": offset + limit < len(rec.get("rows", [])),
                "content": rec.get("content", "") if rec.get("kind") == "code" else None}

    def add(self, parsed: dict, derived_from: str = "", transform_log: list[str] | None = None) -> dict:
        did = uuid.uuid4().hex[:16]
        rec = {
            "id": did, "name": str(parsed.get("name") or "dataset")[:120],
            "kind": parsed.get("kind", "table"), "suffix": parsed.get("suffix", ""),
            "size": int(parsed.get("size") or 0),
            "created_at": datetime.now().strftime("%Y-%m-%dT%H:%M:%S"),
            "columns": parsed.get("columns", []),
            "rows": parsed.get("rows", []),
            "row_count": len(parsed.get("rows", [])),
            "truncated": bool(parsed.get("truncated", False)),
            "derived_from": derived_from or None,
            "transform_log": transform_log or [],
            "content": parsed.get("content", ""),
            "outline": parsed.get("outline", {}),
            "sheets": parsed.get("sheets", {}),
            "sheets_info": {k: {"columns": v.get("columns", []), "row_count": len(v.get("rows", []))}
                            for k, v in (parsed.get("sheets") or {}).items()},
        }
        with self._lock:
            tmp = self._path(did).with_suffix(".tmp")
            tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
            tmp.replace(self._path(did))
        return self._meta(rec)

    def select_sheet(self, did: str, sheet: str) -> dict | None:
        rec = self.get(did)
        if rec is None or sheet not in rec.get("sheets", {}):
            return None
        table = rec["sheets"][sheet]
        return self.add({"name": f"{Path(rec['name']).stem} · {sheet}.csv", "kind": "table",
                         "suffix": ".csv", "size": rec.get("size", 0),
                         "columns": table.get("columns", []), "rows": table.get("rows", []),
                         "truncated": table.get("truncated", False)},
                        derived_from=did, transform_log=[f"选择工作表「{sheet}」"])

    def delete(self, did: str) -> bool:
        with self._lock:
            p = self._path(did)
            if not p.is_file():
                return False
            p.unlink()
            return True

    def clear(self) -> int:
        with self._lock:
            files = list(self.root.glob("*.json"))
            for p in files:
                p.unlink()
            return len(files)


def code_enabled(public_host: bool) -> bool:
    """Code execution is on by default locally; public hosts must opt in."""
    override = os.environ.get("SOJOURNER_DATA_CODE")
    if override is not None:
        return override == "1"
    return not public_host


def capabilities(public_host: bool = False) -> dict:
    try:
        import pandas
        has_pandas = True
        pandas_version = pandas.__version__
    except ImportError:
        has_pandas = False
        pandas_version = None
    return {
        "max_file_mb": MAX_FILE_BYTES // (1024 * 1024),
        "max_rows": MAX_ROWS,
        "formats": sorted(TABLE_SUFFIXES | CODE_SUFFIXES),
        "code_execution": code_enabled(public_host),
        "code_timeout": CODE_TIMEOUT,
        "pandas": has_pandas,
        "pandas_version": pandas_version,
        "ops": sorted(OPS),
        "privacy": "所有上传文件、清洗与分析结果仅保存在本机，不调用外部模型或平台 token",
    }
