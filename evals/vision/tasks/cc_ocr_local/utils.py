"""Upstream CC-OCR task functions, unchanged; only the generation settings differ (see SOURCE.txt)."""

from lmms_eval.tasks.cc_ocr.utils import (  # noqa: F401
    cc_ocr_agg_ocr_macro_f1,
    cc_ocr_agg_ocr_micro_f1,
    cc_ocr_doc_to_target,
    cc_ocr_doc_to_text,
    cc_ocr_doc_to_visual,
    cc_ocr_process_results,
)
