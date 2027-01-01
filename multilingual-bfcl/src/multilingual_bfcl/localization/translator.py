"""
Translation transforms for BFCL test cases — batch-API ready.

This module no longer makes its own (synchronous) API calls. Instead it provides
the pure pieces the batch driver needs:

  - LocalizationLevel       : which parts of a test case get translated
  - build_input()           : one batch item = one (test_case, locale) — packs the
                              query messages and (for FULL) the textual ground-truth
                              parameter values into a single JSON payload
  - build_prompt()/render_messages(): the prompt template and the OpenAI-style
                              message list handed to the Azure Batch API
  - parse_translation()     : parse the model's JSON reply
  - apply_translation()     : reassemble a translated test_case (with inline ground_truth)

LocalizationLevel controls scope:
  - QUERY : Only the user-facing query is translated. Ground-truth parameter
            values are left unchanged. Function definitions stay in English.
  - FULL  : The query AND the *textual* ground-truth parameter values are
            translated, including strings nested inside array or object
            candidates (e.g. [["tomatoes", "lettuce"]] or {"industries": [...]}).
            In the function definitions (distractors included), textual `enum`
            options and `default` values are translated too. Ground-truth values of
            enum parameters are not sent to the model separately: they are replaced
            by the translation of the matching enum option, so the ground truth is
            always a member of the translated enum.
            Function names, parameter names, descriptions, numbers, dates, etc.
            all stay unchanged.
"""

from __future__ import annotations

import copy
import json
import re
import sys
from enum import Enum
from typing import Any, Callable, Iterator

from multilingual_bfcl.experiment_names import experiment_of_level
from multilingual_bfcl.localization.locale_config import Locale


class LocalizationLevel(str, Enum):
    # Only the user-visible query is translated (ground truth untouched).
    QUERY = "query"
    # Query + textual ground-truth values + function enum options / defaults.
    FULL = "full"


# ---------------------------------------------------------------------------
# Local "is this worth translating?" skip — mirrors classify_benchmark.py.
# Strings that are clearly language-invariant never reach the model: numbers,
# booleans, dates/times, and empty strings.
# ---------------------------------------------------------------------------
_NON_TRANSLATABLE_STRING_RE = re.compile(
    r"""^\s*(
        true|false
        |[-+]?\d+(\.\d+)?([eE][-+]?\d+)?                              # number
        |\d{4}[-/.]\d{1,2}[-/.]\d{1,2}([ T]\d{1,2}:\d{2}(:\d{2})?)?  # ISO-ish date(/time)
        |\d{1,2}[-/.]\d{1,2}[-/.]\d{2,4}([ T]\d{1,2}:\d{2}(:\d{2})?)?  # day-first/US date(/time)
        |\d{1,2}:\d{2}(:\d{2})?                                        # time
    )\s*$""",
    re.IGNORECASE | re.VERBOSE,
)


def is_translatable_string(value: Any) -> bool:
    """True only for a non-empty string that is not a number/bool/date/time.

    The model still gets the final say (it is told to leave identifiers, enums,
    code, units, etc. unchanged); this just avoids sending obviously invariant
    scalars and keeps the payload small.
    """
    return (
        isinstance(value, str)
        and value.strip() != ""
        and _NON_TRANSLATABLE_STRING_RE.match(value) is None
    )


# ---------------------------------------------------------------------------
# Prompt
# ---------------------------------------------------------------------------
SYSTEM_PROMPT = """\
You are a professional translator localizing function-calling benchmark data \
into {language}. Follow these rules strictly:
1. Translate ALL natural-language text into {language} faithfully and idiomatically. \
This INCLUDES proper nouns — names of people, places, countries, organizations, \
brands, teams, events, months, etc. Use the established {language} form when one \
exists; otherwise transliterate the word phonetically into the {language} script. \
Do NOT leave such words in English.
2. Leave UNCHANGED only genuinely non-linguistic tokens: JSON keys, function names, \
parameter names, programming identifiers and variable names, code, mathematical \
expressions, file paths, URLs, and pure numbers/booleans/dates.
3. Do not add, remove, or reorder information.
4. Locale conventions for numbers/dates: {hints}
5. Output ONLY a JSON object — no explanation, no markdown fences."""

# Two slots are filled per-level with str.format(): {values_instruction} and
# {output_json}. The LangChain runtime variables are written doubled ({{language}},
# {{payload}}) so they survive that .format() pass as single-brace placeholders,
# and the literal JSON braces shown to the model come from the {output_json} value
# (also doubled, so LangChain renders them as a literal { } at invoke time).
HUMAN_TEMPLATE = """\
Translate the JSON below into {{language}}.

- "queries": user messages — translate each one fully into {{language}}.
{values_instruction}Return ONLY a JSON object with the SAME keys and the SAME number \
of items in each list, in the same order:
{output_json}

INPUT:
{{payload}}"""

# Note on braces: this string is inserted into HUMAN_TEMPLATE as a .format() VALUE,
# so its braces are NOT processed at that pass. Write {language} single (a LangChain
# runtime variable filled later) and any literal JSON braces doubled ({{ }}).
_VALUES_INSTRUCTION = (
    '- "values": ground-truth argument values. Each item is an object '
    '{{"param": <name>, "description": <what the parameter means>, "value": <the value>}} '
    "given only for context. Every item was pre-screened as a natural-language value, "
    'so translate its "value" into {language} — translate or transliterate proper nouns '
    "exactly as in rule 1. Keep a value unchanged ONLY if it is genuinely a code token, "
    "programming identifier, file path, or URL. Output \"values\" as a flat list of the "
    "translated value strings, one per input item, in the same order.\n"
    '- "enums": the allowed options of enum parameters. Each item is an object '
    '{{"function", "param", "description", "options": [...]}}; everything except '
    '"options" is context only. Translate EVERY natural-language option into {language}, '
    "consistently with how the queries word it, including options written in "
    "snake_case or another identifier style (translate the words, keep the style). "
    "Options of one parameter must stay distinct from each other. Keep an option "
    "unchanged ONLY if it is a symbol, code or file format with no {language} equivalent "
    '(e.g. "AA", "json"). Output "enums" as a list of lists of strings: one inner list per '
    "input item, with the same number of options in the same order.\n"
    '- "defaults": default values of parameters, in the same object format as "values". '
    'Translate each "value" under the same rules, and output "defaults" as a flat list of '
    "strings, one per input item, in the same order.\n"
)

# Expected output object per level (doubled braces -> literal braces in the prompt).
_OUTPUT_JSON = {
    LocalizationLevel.QUERY: '{{"queries": [...]}}',
    LocalizationLevel.FULL: (
        '{{"queries": [...], "values": [...], "enums": [[...], ...], "defaults": [...]}}'
    ),
}


def build_human_template(level: LocalizationLevel) -> str:
    """Format HUMAN_TEMPLATE for a level.

    The "queries" line is always present; the "values"/"enums"/"defaults"
    instructions are only inserted for FULL, and the expected output JSON object is
    adjusted to match.
    """
    return HUMAN_TEMPLATE.format(
        values_instruction=_VALUES_INSTRUCTION if level == LocalizationLevel.FULL else "",
        output_json=_OUTPUT_JSON[level],
    )


def build_prompt(level: LocalizationLevel):
    """The ChatPromptTemplate for translation (variables: language, hints, payload)."""
    from langchain_core.prompts import ChatPromptTemplate

    return ChatPromptTemplate.from_messages([
        ("system", SYSTEM_PROMPT),
        ("human", build_human_template(level)),
    ])


def render_messages(level: LocalizationLevel, variables: dict[str, str]) -> list[dict[str, str]]:
    """Render the prompt for one batch item into OpenAI-style chat messages.

    `variables` fills the template slots (language, hints, payload). The result is a
    list of {"role": ..., "content": ...} dicts ready to drop into a chat.completions
    request body (used for the Azure Batch API).
    """
    from langchain_core.messages import SystemMessage

    messages = build_prompt(level).format_messages(**variables)
    return [
        {"role": "system" if isinstance(m, SystemMessage) else "user", "content": m.content}
        for m in messages
    ]


# ---------------------------------------------------------------------------
# Extracting the units to translate (deterministic order — submit & retrieve
# recompute the same lists, so results map back positionally).
# ---------------------------------------------------------------------------

def collect_query_texts(question: list[list[dict[str, str]]]) -> list[str]:
    """Ordered list of user-message contents across all turns."""
    return [
        msg["content"]
        for turn in question
        for msg in turn
        if msg.get("role") == "user"
    ]


def _param_schemas(functions: list[dict[str, Any]]) -> dict[tuple[str, str], dict]:
    """Map (function_name, param_name) -> parameter schema for context lookup."""
    out: dict[tuple[str, str], dict] = {}
    for func in functions:
        name = func.get("name", "")
        props = func.get("parameters", {}).get("properties", {})
        for param, pdef in props.items():
            if isinstance(pdef, dict):
                out[(name, param)] = pdef
    return out


# A visitor receives (param_label, description, string) for every translatable
# string and returns its replacement.
Visitor = Callable[[str, str, str], str]
# Receives (enum schema, string) for every translatable enum-constrained string.
EnumVisitor = Callable[[dict, str], str]


def walk_value(
    value: Any,
    schema: dict,
    label: str,
    desc: str,
    visit: Visitor,
    visit_enum: EnumVisitor | None = None,
) -> Any:
    """Recursively rebuild `value`, passing every translatable string through `visit`.

    Handles the nested ground-truth shapes as well as plain strings:
      - array candidates:   ["Sam", "Alice", "Jack"]          (items schema)
      - nested params:      {"min": [300000], "max": [400000]} (properties schema)
      - lists of objects:   [{"field": ["age"], ...}, ...]
    Dict KEYS are never translated. Traversal order is deterministic (list order,
    then dict insertion order), so collecting and applying line up positionally.
    Enum-constrained values (the schema, or an array's items schema, has "enum")
    never go through `visit`: they must equal one of the enum's options, so they are
    passed to `visit_enum` instead, or left unchanged when it is not given.
    """
    if isinstance(value, str):
        if not is_translatable_string(value):
            return value
        if "enum" in schema:
            return visit_enum(schema, value) if visit_enum else value
        return visit(label, desc, value)
    if isinstance(value, list):
        items = schema.get("items")
        child = items if (schema.get("type") in ("array", "list", "tuple")
                          and isinstance(items, dict)) else schema
        # Array items: the parent's description ("Items to buy") is more telling than
        # the generic items one ("an item"), so it wins when present.
        child_desc = desc or child.get("description", "")
        return [walk_value(v, child, label, child_desc, visit, visit_enum) for v in value]
    if isinstance(value, dict):
        props = schema.get("properties")
        if not isinstance(props, dict):
            items = schema.get("items")
            props = items.get("properties") if isinstance(items, dict) else None
        props = props if isinstance(props, dict) else {}
        out = {}
        for key, sub in value.items():
            sub_schema = props.get(key) if isinstance(props.get(key), dict) else {}
            sub_desc = sub_schema.get("description") or desc
            out[key] = walk_value(sub, sub_schema, f"{label}.{key}", sub_desc, visit, visit_enum)
        return out
    return value


def walk_ground_truth(
    ground_truth: list[dict],
    visit: Visitor,
    functions: list[dict[str, Any]] | None = None,
    visit_enum: EnumVisitor | None = None,
) -> list[dict]:
    """Return a copy of `ground_truth` with every translatable string (at any
    nesting depth) replaced by visit(param_label, description, string), or by
    visit_enum(schema, string) when it is constrained by an enum (see walk_value).

    Ground-truth format: [{func_name: {param: [acceptable_value, ...]}}], where an
    acceptable value may itself be a string, a list, or a dict of nested params.
    """
    schemas = _param_schemas(functions or [])
    new_gt: list[dict] = []
    for call in ground_truth:
        new_call = {}
        for func_name, params in call.items():
            if not isinstance(params, dict):
                new_call[func_name] = params
                continue
            new_params = {}
            for param, value_list in params.items():
                schema = schemas.get((func_name, param), {})
                desc = schema.get("description", "")
                if isinstance(value_list, list):
                    # Top level is the list of acceptable candidates — each candidate
                    # has the param's own schema (not its items schema).
                    new_params[param] = [
                        walk_value(v, schema, param, desc, visit, visit_enum)
                        for v in value_list
                    ]
                else:
                    new_params[param] = walk_value(
                        value_list, schema, param, desc, visit, visit_enum)
            new_call[func_name] = new_params
        new_gt.append(new_call)
    return new_gt


def collect_textual_values(
    ground_truth: list[dict],
    functions: list[dict[str, Any]] | None = None,
) -> list[str]:
    """Ordered list of ground-truth argument values worth translating.

    Includes strings nested inside array / object candidates. The order here is
    the exact order in which apply_translation() puts the translations back.
    Pass the entry's `functions` so enum-constrained values are skipped exactly as
    in collect_textual_value_contexts (what the model is sent); without them every
    string counts, enums included.
    """
    values: list[str] = []

    def visit(_label: str, _desc: str, s: str) -> str:
        values.append(s)
        return s

    walk_ground_truth(ground_truth, visit, functions)
    return values


def dedupe_candidates(gt: list[dict]) -> tuple[list[dict], int]:
    """Drop exact-duplicate candidates per parameter (first occurrence kept).

    Translation can map two English candidates (["Criminal Law"], ["criminal law"])
    to the same localized string. Returns (new_gt, number_of_candidates_removed).
    """
    removed = 0
    out = []
    for call in gt:
        new_call = {}
        for func_name, params in call.items():
            if not isinstance(params, dict):
                new_call[func_name] = params
                continue
            new_params = {}
            for param, candidates in params.items():
                if not isinstance(candidates, list):
                    new_params[param] = candidates
                    continue
                seen: set[str] = set()
                kept = []
                for c in candidates:
                    k = json.dumps(c, ensure_ascii=False, sort_keys=True)
                    if k not in seen:
                        seen.add(k)
                        kept.append(c)
                removed += len(candidates) - len(kept)
                new_params[param] = kept
            new_call[func_name] = new_params
        out.append(new_call)
    return out, removed


def collect_textual_value_contexts(
    test_case: dict[str, Any], ground_truth: list[dict]
) -> list[dict[str, str]]:
    """Like collect_textual_values, but each value carries its parameter context.

    Returns objects {"param", "description", "value"} in the SAME order as
    collect_textual_values, so apply_translation can still map results back
    positionally. The description is looked up from the test case's function defs
    (for nested values: the nested property's / array items' description, falling
    back to the parent parameter's). Nested params are labelled "parent.child".
    """
    items: list[dict[str, str]] = []

    def visit(label: str, desc: str, s: str) -> str:
        items.append({"param": label, "description": desc, "value": s})
        return s

    walk_ground_truth(ground_truth, visit, test_case.get("function", []))
    return items


# ---------------------------------------------------------------------------
# Enum options and default values inside the function definitions
# ---------------------------------------------------------------------------

# Stringified "no value" defaults: programming sentinels, not natural language.
_SENTINEL_DEFAULTS = frozenset({"null", "none", "nil", "nan", "undefined"})


def iter_param_schemas(
    functions: list[dict[str, Any]],
) -> Iterator[tuple[str, str, str, dict]]:
    """Yield (function_name, param_label, description, schema) for every parameter
    schema at any depth, in a deterministic order.

    Only "properties" and "items" are followed, so a parameter that happens to be
    *named* "enum" or "default" is not mistaken for the schema keyword. Array items
    share their parent's label and fall back to its description.
    """
    def walk(func: str, label: str, desc: str, schema: dict):
        desc = schema.get("description") or desc
        yield func, label, desc, schema
        items = schema.get("items")
        if isinstance(items, dict):
            yield from walk(func, label, desc, items)
        props = schema.get("properties")
        if isinstance(props, dict):
            for name, sub in props.items():
                if isinstance(sub, dict):
                    yield from walk(func, f"{label}.{name}" if label else name, desc, sub)

    for func in functions:
        params = func.get("parameters")
        if isinstance(params, dict):
            yield from walk(func.get("name", ""), "", "", params)


def _textual_options(schema: dict) -> list[str]:
    """Distinct enum options of this schema node that are worth translating."""
    enum = schema.get("enum")
    if not isinstance(enum, list):
        return []
    return list(dict.fromkeys(o for o in enum if is_translatable_string(o)))


def _enum_schema(schema: dict) -> dict | None:
    """The node holding the enum for this parameter: itself, or its array items."""
    for node in (schema, schema.get("items")):
        if isinstance(node, dict) and isinstance(node.get("enum"), list):
            return node
    return None


def _lookup_option(value: str, options: dict[str, str]) -> str | None:
    """Translate `value` through an {english option: translated option} map.

    Also accepts a differently-cased option, and a comma-separated list of options
    (e.g. the default "timings, exhibitions"). None if it isn't made of options.
    """
    if value in options:
        return options[value]
    folded = {k.casefold(): v for k, v in options.items()}
    if value.casefold() in folded:
        return folded[value.casefold()]
    parts = [p.strip().casefold() for p in value.split(",")]
    if len(parts) > 1 and all(p in folded for p in parts):
        return ", ".join(folded[p] for p in parts)
    return None


def walk_default(value: Any, visit: Callable[[str], str]) -> Any:
    """Rebuild a default value, passing every translatable string through `visit`."""
    if isinstance(value, str):
        if not is_translatable_string(value) or value.strip().lower() in _SENTINEL_DEFAULTS:
            return value
        return visit(value)
    if isinstance(value, list):
        return [walk_default(v, visit) for v in value]
    if isinstance(value, dict):
        return {k: walk_default(v, visit) for k, v in value.items()}
    return value


def collect_enum_contexts(functions: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """One {"function", "param", "description", "options"} item per textual enum."""
    return [
        {"function": func, "param": label, "description": desc, "options": options}
        for func, label, desc, schema in iter_param_schemas(functions)
        if (options := _textual_options(schema))
    ]


def collect_default_contexts(functions: list[dict[str, Any]]) -> list[dict[str, str]]:
    """{"param", "description", "value"} per textual default that the model must
    translate. Defaults made of enum options are excluded: they are derived from the
    translated options instead."""
    items: list[dict[str, str]] = []
    for _func, label, desc, schema in iter_param_schemas(functions):
        if "default" not in schema:
            continue
        options = {o: o for o in _textual_options(_enum_schema(schema) or {})}

        def visit(s: str) -> str:
            if _lookup_option(s, options) is None:
                items.append({"param": label, "description": desc, "value": s})
            return s

        walk_default(schema["default"], visit)
    return items


def _enum_reply_problem(
    enums: list, defaults: list, functions: list[dict[str, Any]]
) -> str | None:
    """Why the reply's "enums"/"defaults" can't be applied to `functions`, or None."""
    expected = collect_enum_contexts(functions)
    if len(enums) != len(expected):
        return f"expected {len(expected)} enum list(s), got {len(enums)}"
    for item, translated in zip(expected, enums):
        where = f"enum {item['function']}.{item['param']}"
        if not isinstance(translated, list) or len(translated) != len(item["options"]):
            return f"{where}: expected {len(item['options'])} option(s), got {translated!r}"
        if not all(isinstance(t, str) and t.strip() for t in translated):
            return f"{where}: empty or non-string option in {translated!r}"
        if len(set(translated)) != len(translated):
            return f"{where}: translated options are not distinct: {translated!r}"
    n_defaults = len(collect_default_contexts(functions))
    if len(defaults) != n_defaults:
        return f"expected {n_defaults} default(s), got {len(defaults)}"
    if not all(isinstance(d, str) and d.strip() for d in defaults):
        return f"empty or non-string default in {defaults!r}"
    return None


def _option_maps(functions: list[dict[str, Any]], enums: list[list[str]]) -> dict[int, dict[str, str]]:
    """{id(schema node): {english option: translated option}} for `functions`."""
    translated = iter(enums)
    return {
        id(schema): dict(zip(options, next(translated)))
        for _func, _label, _desc, schema in iter_param_schemas(functions)
        if (options := _textual_options(schema))
    }


def _ground_truth_pairs(before: list[dict], after: list[dict]) -> dict[tuple[str, str], dict[str, str]]:
    """{(function, param): {english candidate: translated candidate}}, strings only."""
    pairs: dict[tuple[str, str], dict[str, str]] = {}
    for old_call, new_call in zip(before, after):
        for func, params in old_call.items():
            if not isinstance(params, dict):
                continue
            for param, old in params.items():
                new = new_call[func][param]
                if isinstance(old, list):
                    pairs.setdefault((func, param), {}).update(
                        (o, n) for o, n in zip(old, new) if isinstance(o, str))
    return pairs


def translate_functions(
    functions: list[dict[str, Any]],
    option_maps: dict[int, dict[str, str]],
    defaults: list[str],
    gt_pairs: dict[tuple[str, str], dict[str, str]],
) -> list[dict[str, Any]]:
    """Copy of `functions` with translated enum options and default values.

    A default that is also a ground-truth candidate of the same parameter takes the
    ground truth's translation, so that the two stay equal.
    """
    new_functions = copy.deepcopy(functions)
    di = iter(defaults)
    for (func, label, _desc, old), (*_, new) in zip(
        iter_param_schemas(functions), iter_param_schemas(new_functions)
    ):
        if id(old) in option_maps:
            options = option_maps[id(old)]
            new["enum"] = [options.get(o, o) if isinstance(o, str) else o for o in old["enum"]]
        if "default" in old:
            options = option_maps.get(id(_enum_schema(old)), {})
            candidates = gt_pairs.get((func, label), {})

            def visit(s: str) -> str:
                option = _lookup_option(s, options)
                if option is not None:
                    return option
                translated = next(di)
                return candidates.get(s, translated)

            new["default"] = walk_default(old["default"], visit)
    return new_functions


def copy_enums_and_defaults(
    source: list[dict[str, Any]], target: list[dict[str, Any]]
) -> list[dict[str, Any]]:
    """Copy of `target` whose enums and defaults are those of `source`.

    Everything else in `target` (notably its descriptions) is kept. Raises ValueError
    if the two don't define the same functions and parameters, with the same types.
    """
    new_target = copy.deepcopy(target)
    src_nodes = list(iter_param_schemas(source))
    dst_nodes = list(iter_param_schemas(new_target))

    def shape(nodes):
        return [(func, label, schema.get("type")) for func, label, _desc, schema in nodes]

    if ([f.get("name") for f in source] != [f.get("name") for f in target]
            or shape(src_nodes) != shape(dst_nodes)):
        raise ValueError("function names, parameters or types differ")
    for (*_, src), (*_, dst) in zip(src_nodes, dst_nodes):
        for key in ("enum", "default"):
            if key in src:
                dst[key] = copy.deepcopy(src[key])
            else:
                dst.pop(key, None)
    return new_target


# ---------------------------------------------------------------------------
# Language hints — annotate natural-language parameters with the set of
# languages their value may be given in (e.g. "Languages: English, Hebrew.").
#
# Detection combines two signals so that distractor functions — which are never
# referenced by the ground truth — are covered as well as the correct one:
#   - Ground truth refines: a parameter present in the entry's ground truth is
#     natural-language iff at least one of its GT values passes is_translatable_string
#     (the "basic regex" — not a number/bool/date). This correctly skips a
#     string-typed param whose actual value is really a number/date/code.
#   - Schema fallback: a parameter NOT in the ground truth (i.e. living only in a
#     distractor function) is natural-language iff its schema type is a string, or
#     an array/list of strings.
# Enums (including array-item enums) are never tagged.
# ---------------------------------------------------------------------------

def _has_enum(pdef: dict[str, Any]) -> bool:
    """True if the parameter (or, for arrays, its items) is constrained to an enum."""
    if "enum" in pdef:
        return True
    items = pdef.get("items")
    return isinstance(items, dict) and "enum" in items


def _is_textual_schema(pdef: dict[str, Any]) -> bool:
    """True if the schema type is a string, or an array/list whose items are strings."""
    ptype = pdef.get("type")
    if ptype == "string":
        return True
    if ptype in ("array", "list"):
        items = pdef.get("items")
        return isinstance(items, dict) and items.get("type") == "string"
    return False


def is_natural_language_param(
    pdef: dict[str, Any],
    gt_values: list | None,
) -> bool:
    """Whether a parameter should carry a language hint.

    `gt_values` is the parameter's ground-truth value list, or None when the
    parameter does not appear in the ground truth (a distractor param). Strings
    nested inside array/object candidates count as natural-language values. Enums are
    always rejected; otherwise ground truth decides when present, and the schema
    type is the fallback when it is absent.
    """
    if _has_enum(pdef):
        return False
    if gt_values is not None:
        # Look at every candidate at any depth, so array/object values such as
        # [["Sam", "Alice"]] or [{"industries": ["health"]}] count too.
        found: list[str] = []

        def visit(_label: str, _desc: str, s: str) -> str:
            found.append(s)
            return s

        walk_value(gt_values, {}, "", "", visit)
        return bool(found)
    return _is_textual_schema(pdef)


def add_language_hints_to_entry(
    entry: dict[str, Any],
    languages: str,
    template: str = "Languages: {languages}.",
) -> int:
    """Append a language hint to each natural-language parameter's description.

    A parameter is natural-language per is_natural_language_param: ground truth
    decides for params it references (the correct function), and the schema type is
    the fallback for distractor-function params it does not. Enums are never tagged.
    Mutates `entry` in place; returns the number of parameter descriptions modified.
    """
    functions = entry.get("function", [])

    # (func_name, param) -> ground-truth value list, used to refine detection.
    gt_values: dict[tuple[str, str], list] = {}
    for call in entry.get("ground_truth", []):
        for func_name, params in call.items():
            for param, value_list in params.items():
                gt_values[(func_name, param)] = value_list

    hint = template.format(languages=languages)
    modified = 0
    for func in functions:
        name = func.get("name", "")
        props = func.get("parameters", {}).get("properties", {})
        for param, pdef in props.items():
            if not is_natural_language_param(pdef, gt_values.get((name, param))):
                continue
            desc = pdef.get("description", "")
            if hint in desc:  # idempotent — never double-append
                continue
            pdef["description"] = f"{desc} {hint}".strip()
            modified += 1
    return modified


def messages_key(test_case: dict[str, Any]) -> str:
    """Key holding the conversation turns: "messages" (current format) or legacy "question"."""
    return "messages" if "messages" in test_case else "question"


def build_input(
    test_case: dict[str, Any],
    locale: Locale,
    level: LocalizationLevel,
) -> dict[str, str]:
    """Build the chain-input dict for one (test_case, locale) batch item.

    The payload mirrors the level: QUERY sends only {"queries": [...]}, while FULL
    also sends "values" (textual values of the entry's inline `ground_truth`),
    "enums" and "defaults" (textual options / defaults of its function definitions).
    """
    queries = collect_query_texts(test_case.get(messages_key(test_case), []))
    payload_obj: dict[str, list] = {"queries": queries}
    if level == LocalizationLevel.FULL:
        payload_obj["values"] = collect_textual_value_contexts(
            test_case, test_case.get("ground_truth", [])
        )
        functions = test_case.get("function", [])
        payload_obj["enums"] = collect_enum_contexts(functions)
        payload_obj["defaults"] = collect_default_contexts(functions)

    payload = json.dumps(payload_obj, ensure_ascii=False)
    hints = "; ".join(locale.model_hints) if locale.model_hints else "none"
    return {"language": locale.name, "hints": hints, "payload": payload}


# ---------------------------------------------------------------------------
# Parsing the model reply
# ---------------------------------------------------------------------------

def parse_translation(raw: str, entry_id: str) -> dict[str, list] | None:
    """Parse the model's JSON reply into {"queries", "values", "enums", "defaults"}.

    The last three default to [] when absent (QUERY level, or nothing to translate).
    Returns None (and warns) if the JSON cannot be parsed or is malformed.
    """
    text = raw.strip()
    if text.startswith("```"):
        text = text.split("\n", 1)[1].rsplit("```", 1)[0].strip()

    try:
        obj = json.loads(text)
    except json.JSONDecodeError:
        start, end = text.find("{"), text.rfind("}") + 1
        if start != -1 and end > start:
            try:
                obj = json.loads(text[start:end])
            except json.JSONDecodeError:
                print(f"[WARN] Could not parse JSON for {entry_id}: {raw!r}", file=sys.stderr)
                return None
        else:
            print(f"[WARN] No JSON found for {entry_id}: {raw!r}", file=sys.stderr)
            return None

    queries = obj.get("queries")
    values = obj.get("values", [])
    enums = obj.get("enums", [])
    defaults = obj.get("defaults", [])
    if not all(isinstance(x, list) for x in (queries, values, enums, defaults)):
        print(f"[WARN] {entry_id}: 'queries'/'values'/'enums'/'defaults' missing or not "
              f"a list: {obj!r}", file=sys.stderr)
        return None

    # Be tolerant if the model echoed the value context objects instead of plain
    # strings, e.g. {"param":..., "value":"..."} — pull the translated value out.
    values = [v.get("value", "") if isinstance(v, dict) else v for v in values]
    defaults = [d.get("value", "") if isinstance(d, dict) else d for d in defaults]
    enums = [e.get("options") if isinstance(e, dict) else e for e in enums]
    return {"queries": queries, "values": values, "enums": enums, "defaults": defaults}


# ---------------------------------------------------------------------------
# Reassembling the translated test case (ground truth travels inline)
# ---------------------------------------------------------------------------

def _suffixed_id(base_id: str, locale: Locale) -> str:
    return f"{base_id}_{locale.code}"


def apply_translation(
    test_case: dict[str, Any],
    locale: Locale,
    level: LocalizationLevel,
    parsed: dict[str, list],
) -> dict[str, Any] | None:
    """Build the translated test-case entry, including its `ground_truth`.

    QUERY keeps the ground truth and functions unchanged; FULL substitutes the
    translated textual values, enum options and defaults. Returns None if the reply
    doesn't match what we sent (the caller should treat that as a failed entry).
    """
    queries = parsed["queries"]
    values = parsed["values"]
    new_id = _suffixed_id(test_case["id"], locale)
    mkey = messages_key(test_case)

    expected_queries = collect_query_texts(test_case.get(mkey, []))
    if len(queries) != len(expected_queries):
        print(
            f"[WARN] {new_id}: expected "
            f"{len(expected_queries)} query string(s), got {len(queries)}.",
            file=sys.stderr,
        )
        return None

    # --- translated messages ---
    new_messages = copy.deepcopy(test_case.get(mkey, []))
    qi = iter(queries)
    for turn in new_messages:
        for msg in turn:
            if msg.get("role") == "user":
                msg["content"] = next(qi)

    # --- ground truth + function enums/defaults (translated only for FULL) ---
    ground_truth = copy.deepcopy(test_case.get("ground_truth", []))
    new_functions = None
    if level == LocalizationLevel.FULL:
        # Same walk (functions included, so enums are skipped) as build_input used
        # to collect the values, so the translations line up positionally —
        # top-level and nested strings alike.
        functions = test_case.get("function", [])
        expected_values = collect_textual_values(ground_truth, functions)
        if len(values) != len(expected_values):
            print(
                f"[WARN] {new_id}: expected {len(expected_values)} "
                f"value(s), got {len(values)}.",
                file=sys.stderr,
            )
            return None
        problem = _enum_reply_problem(parsed["enums"], parsed["defaults"], functions)
        if problem:
            print(f"[WARN] {new_id}: {problem}.", file=sys.stderr)
            return None

        option_maps = _option_maps(functions, parsed["enums"])

        def visit_enum(schema: dict, value: str) -> str:
            option = _lookup_option(value, option_maps.get(id(schema), {}))
            if option is None:
                print(f"[WARN] {new_id}: ground-truth value {value!r} is not one of the "
                      f"enum options {schema['enum']!r}; left unchanged.", file=sys.stderr)
                return value
            return option

        vi = iter(values)
        english_gt = ground_truth
        ground_truth = walk_ground_truth(
            english_gt, lambda _l, _d, _s: next(vi), functions, visit_enum)
        new_functions = translate_functions(
            functions, option_maps, parsed["defaults"],
            _ground_truth_pairs(english_gt, ground_truth))
        ground_truth, _ = dedupe_candidates(ground_truth)

    entry = {k: copy.deepcopy(v) for k, v in test_case.items() if k != "ground_truth"}
    entry[mkey] = new_messages
    if new_functions is not None and "function" in entry:
        entry["function"] = new_functions
    entry["id"] = new_id
    entry["source_id"] = test_case["id"]
    entry["locale"] = locale.code
    entry["localization_level"] = experiment_of_level(level.value)
    entry["ground_truth"] = ground_truth
    return entry
