"""Phase 10.2 legacy geometric handwriting integration."""

MODES = {
    "baseline": "Phase 3.12 字形",
    "hierarchical": "階層変位",
    "transfer": "筆跡特徴合成",
    "parts": "部品形状・配置",
    "hybrid": "部品と筆跡の統合",
    "hybrid-selective": "接続を保つ部品と筆跡の統合",
}
CHANNELS = ("stroke", "placement", "space", "guard", "gap")
KNOBS = tuple(f"legacy_{key}" for key in CHANNELS)
SELECTORS = ("legacy_method", "legacy_shape_writer", "legacy_space_writer", "legacy_objective")
DEFAULTS = {
    "legacy_method": "transfer", "legacy_objective": "legacy", "legacy_shape_writer": "0", "legacy_space_writer": "0",
    "legacy_stroke": 0.35, "legacy_placement": 0.25, "legacy_space": 0.25,
    "legacy_guard": 1.0, "legacy_gap": 0.0,
}


def normalize_rules(raw):
    if not isinstance(raw, dict) or len(raw) > 128:
        raise ValueError("文字別の生成方式は128文字まで設定できます。")
    rules = {}
    for char, rule in raw.items():
        if not isinstance(char, str) or len(char) != 1 or char.isspace() or not isinstance(rule, dict):
            raise ValueError("文字別の生成方式の指定が不正です。")
        parts = rule.get("parts", {})
        method = rule.get("method")
        if (not isinstance(parts, dict) or len(parts) > 32 or
                any(not isinstance(key, str) or len(key) > 80 or value not in MODES for key, value in parts.items()) or
                method is not None and method not in MODES):
            raise ValueError("文字または部品の生成方式が不正です。")
        rules[char] = {**({"method": method} if method else {}), "parts": parts}
    return rules
