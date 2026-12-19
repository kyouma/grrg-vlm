"""Previous-report context; the image-only prompt remains unchanged."""
CONTEXT_PREFIX = (
    "\nClinical background from a previous chest X-ray examination of this patient:\n"
    "<prior_report>\n"
)
CONTEXT_SUFFIX = (
    "\n</prior_report>\n"
    "This is a historical report, not a description of the current image. "
    "Findings may have changed. Assess the current image; do not copy previous "
    "findings or infer their current presence or locations without support from "
    "the current image.\n\n"
)


def escape_context_xml(text: str) -> str:
    """Standard XML text escaping (&, <, >); quotes and all other characters stay as-is.

    This escapes the prior_report delimiters (and any other XML-like tag) without
    changing the wording, numbers or punctuation of the report.
    """
    if not isinstance(text, str):
        raise TypeError("context must be a string")
    return text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;")


def build_context_prompt(native_instr: str, native_query: str, context_en: str | None) -> str:
    """Image-only prompt is the native INSTR+GRG_QUERY unchanged; context adds the block."""
    if context_en is None:
        return native_instr + native_query
    if not isinstance(context_en, str) or not context_en.strip():
        raise ValueError("context_en must be a non-empty string")
    return native_instr + CONTEXT_PREFIX + escape_context_xml(context_en) + CONTEXT_SUFFIX + native_query


