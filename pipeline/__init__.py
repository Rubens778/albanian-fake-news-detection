from pipeline.cleaning        import clean_dataframe, clean_text, format_cleaning_report
from pipeline.preprocessing   import preprocess_dataframe, preprocess_text
from pipeline.feature_engineering import (
    ArticleFeatureExtractor,
    TfidfFeatureExtractor,
    build_feature_matrix,
    build_datasets,
    load_feature_split,
)
from pipeline.stemmer    import stem, stem_text
from pipeline.split      import source_aware_split, save_splits
from pipeline.balancing  import (
    compute_class_weights, smote_resample, log_class_distribution,
    undersample_majority,
)

__all__ = [
    "clean_dataframe", "clean_text", "format_cleaning_report",
    "preprocess_dataframe", "preprocess_text",
    "ArticleFeatureExtractor", "TfidfFeatureExtractor",
    "build_feature_matrix", "build_datasets", "load_feature_split",
    "stem", "stem_text",
    "source_aware_split", "save_splits",
    "compute_class_weights", "smote_resample", "log_class_distribution",
    "undersample_majority",
]
