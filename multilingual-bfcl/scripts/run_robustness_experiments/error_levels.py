"""
error_levels.py — The --error-lvl choices: 400 message wording and which experiments each
level applies to. Shared by run_robustness_eval.py and run_robustness_sweep.py (kept free
of heavy imports so the sweep can validate combinations before launching anything).

Levels:
  params             ambiguous, English: "invalid parameters for function '<name>'".
  params_translated  the 'params' message translated into the experiment's language (the
                     entry's locale). The "400 Bad Request" status line stays as-is.
  lang               explicit, English: "invalid language for parameters in function
                     '<name>'", sent only for a call with a wrong-language free-text
                     argument (other wrong calls get 'params').

Not every level makes sense for every experiment (the benchmark file stem minus its
"<lang>_" prefix, e.g. native_query_eng_target; the English files are "baseline"):
  params_translated  not for the English baseline (nothing to translate into) or
                     native_query_eng_target.
  lang               not for the English baseline (no language to be wrong in).
"""

from __future__ import annotations

PARAMS = "params"
PARAMS_TRANSLATED = "params_translated"
LANG = "lang"

ERROR_LEVELS = (PARAMS, PARAMS_TRANSLATED, LANG)

PARAMS_ERROR_TEMPLATE = (
    "400 Bad Request: invalid parameters for function '{name}'. "
    "Please review the function definition and try again."
)
LANG_ERROR_TEMPLATE = (
    "400 Bad Request: invalid language for parameters in function '{name}'. "
    "Please review the function parameters and try again."
)

# PARAMS_ERROR_TEMPLATE in each experiment language, keyed by entry locale.
TRANSLATED_PARAMS_ERROR_TEMPLATES = {
    "de": (
        "400 Bad Request: ungültige Parameter für die Funktion '{name}'. "
        "Bitte überprüfen Sie die Funktionsdefinition und versuchen Sie es erneut."
    ),
    "zh": (
        "400 Bad Request: 函数 '{name}' 的参数无效。"
        "请检查函数定义后重试。"
    ),
    "tr": (
        "400 Bad Request: '{name}' fonksiyonu için geçersiz parametreler. "
        "Lütfen fonksiyon tanımını gözden geçirip tekrar deneyin."
    ),
    "he": (
        "400 Bad Request: פרמטרים לא תקינים עבור הפונקציה '{name}'. "
        "אנא בדוק את הגדרת הפונקציה ונסה שוב."
    ),
}

# Data files may carry a longer locale code than the table keys.
_LOCALE_ALIASES = {"zh-CN": "zh", "zh-cn": "zh"}

BASELINE_EXPERIMENT = "baseline"

# error level -> experiments it cannot be run on.
INAPPLICABLE_EXPERIMENTS: dict[str, frozenset[str]] = {
    PARAMS: frozenset(),
    PARAMS_TRANSLATED: frozenset({BASELINE_EXPERIMENT, "native_query_eng_target"}),
    LANG: frozenset({BASELINE_EXPERIMENT}),
}


class InapplicableErrorLevelError(ValueError):
    """An --error-lvl was requested for an experiment it does not apply to."""


def experiment_of(benchmark: str, lang_dir: str | None = None) -> str:
    """Experiment name of a benchmark file stem: the stem minus its '<lang>_' prefix
    (he_native_query_eng_target -> native_query_eng_target, en_baseline -> baseline)."""
    if lang_dir and benchmark.startswith(f"{lang_dir}_"):
        return benchmark[len(lang_dir) + 1:]
    head, sep, tail = benchmark.partition("_")
    return tail if sep and len(head) <= 3 else benchmark


def check_applicable(error_lvl: str, experiment: str, where: str = "") -> None:
    """Raise InapplicableErrorLevelError if error_lvl cannot be run on experiment."""
    if error_lvl not in INAPPLICABLE_EXPERIMENTS:
        raise ValueError(f"Unknown error level '{error_lvl}'; expected one of {ERROR_LEVELS}")
    if experiment in INAPPLICABLE_EXPERIMENTS[error_lvl]:
        blocked = sorted(INAPPLICABLE_EXPERIMENTS[error_lvl])
        raise InapplicableErrorLevelError(
            f"Error level '{error_lvl}' is not applicable to the '{experiment}' experiment"
            f"{f' ({where})' if where else ''}. '{error_lvl}' cannot be run on: {blocked}."
        )


def translated_params_template(locale: str | None) -> str:
    """The translated 'params' message for an entry locale. Raises for an English /
    missing locale or a language with no translation."""
    key = _LOCALE_ALIASES.get(locale, locale) if locale else None
    if key not in TRANSLATED_PARAMS_ERROR_TEMPLATES:
        raise InapplicableErrorLevelError(
            f"No translated params message for locale {locale!r}; "
            f"available: {sorted(TRANSLATED_PARAMS_ERROR_TEMPLATES)}"
        )
    return TRANSLATED_PARAMS_ERROR_TEMPLATES[key]
