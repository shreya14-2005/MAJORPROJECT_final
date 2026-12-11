"""Backward-compatible entry point for the disease Grad-CAM implementation."""

import sys
from pathlib import Path


_PROJECT_ROOT = Path(__file__).resolve().parents[1]
if str(_PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(_PROJECT_ROOT))

from explainability.disease_gradcam.gradcam_disease import (
    CLASS_NAMES,
    CSV_NAME,
    EXPECTED_CONFUSIONS,
    IMAGE_SIZE,
    MISCLASSIFICATION_CSV,
    OUTPUT_DIRECTORY_NAME,
    REPORT_NAME,
    build_gradcam_model,
    choose_correct_examples,
    generate_gradcam,
    list_test_images,
    load_class_names,
    load_misclassification_rows,
    main,
    output_subdirectory,
    predict_and_render,
    read_model_input,
    resize_heatmap,
    run_analysis,
    save_visualization,
    write_results_csv,
    write_summary_report,
)


if __name__ == "__main__":
    raise SystemExit(main())
