#!/usr/bin/env Rscript
# Fail-closed export of native SIAMCAT 2.14.0 external predictions to Schema 1.1 long-format CSVs.
#
# Usage:
#   Rscript export_siamcat_to_schema_v1_1.R \
#     siamcat_external_obj.rds target_metadata.csv \
#     PRISM_to_HMP2_matched siamcat_lasso out_predictions.csv out_order.csv [--allow-subset]
#
# Required columns in target_metadata.csv:
#   sample_id, participant_id, binary outcome column (y_true, outcome, or outcome_ibd; 0/1), retained_order (1..n_j)
# Optional column for calendar windows:
#   days_since_enrollment (numeric >= 0)
#
# Fail-closed defaults:
# - Preserves character ID columns (including leading zeros) when reading target_metadata.csv
# - Rejects missing/NA/duplicate sample_id values in either pred_matrix(sc_obj) or target_metadata.csv
# - Rejects unmatched sample_id values between pred_matrix and metadata unless --allow-subset is passed
# - Rejects non-binary outcome_ibd or conflicting labels within the same participant_id (Rule 2)
# - Rejects non-finite or out-of-range probabilities outside [0, 1] without clipping (Rule 3)
# - Validates contiguous 1..n_j retained_order per participant and non-negative days_since_enrollment (Rule 5)

args <- commandArgs(trailingOnly = TRUE)
allow_subset <- "--allow-subset" %in% args
pos_args <- args[args != "--allow-subset"]
if (length(pos_args) < 6) {
  stop("Usage: Rscript export_siamcat_to_schema_v1_1.R <siamcat.rds> <meta.csv> <direction> <model> <out_preds.csv> <out_order.csv> [--allow-subset]")
}

suppressPackageStartupMessages({
  library(SIAMCAT)
})

sc_obj <- readRDS(pos_args[1])

# Read header first so ID columns keep exact character representation (preserving leading zeros)
meta_hdr <- names(read.csv(pos_args[2], nrows = 1, check.names = FALSE))
col_cls <- rep(NA_character_, length(meta_hdr))
names(col_cls) <- meta_hdr
for (id_col in intersect(c("sample_id", "participant_id", "bootstrap_cluster"), meta_hdr)) {
  col_cls[id_col] <- "character"
}
meta      <- read.csv(pos_args[2], stringsAsFactors = FALSE, check.names = FALSE, colClasses = col_cls)
direction <- pos_args[3]
model_id  <- pos_args[4]
out_preds <- pos_args[5]
out_order <- pos_args[6]

# Normalize generic binary outcome column aliases (y_true / outcome / outcome_ibd)
outcome_cols <- intersect(c("outcome_ibd", "y_true", "outcome"), colnames(meta))
if (length(outcome_cols) > 1) {
  stop("Multiple binary outcome column aliases detected in target_metadata.csv (Rule 1)")
}
if (length(outcome_cols) == 1 && outcome_cols[1] != "outcome_ibd") {
  meta$outcome_ibd <- meta[[outcome_cols[1]]]
}

# Validate required metadata columns
req_cols <- c("sample_id", "participant_id", "outcome_ibd", "retained_order")
missing_cols <- setdiff(req_cols, colnames(meta))
if (length(missing_cols) > 0) {
  stop(sprintf("target_metadata.csv missing required columns: %s (Rule 1)", paste(missing_cols, collapse = ", ")))
}

meta$sample_id <- as.character(meta$sample_id)
meta$participant_id <- as.character(meta$participant_id)
if (any(is.na(meta$sample_id) | trimws(meta$sample_id) == "") ||
    any(is.na(meta$participant_id) | trimws(meta$participant_id) == "")) {
  stop("Missing or empty sample_id or participant_id in target_metadata.csv (Rule 1)")
}
if (anyDuplicated(meta$sample_id) != 0) {
  stop("Duplicate sample_id values detected in target_metadata.csv (Rule 1)")
}

# pred_matrix(sc_obj) has rows = sample_id and cols = CV repeats/seeds (each column
# averages the internal k-fold models of that repeat -> preaveraged_repeated_cv).
pm <- pred_matrix(sc_obj)
if (is.null(pm) || nrow(pm) == 0 || ncol(pm) == 0) {
  stop("SIAMCAT pred_matrix(sc_obj) is empty (Rule 1)")
}
pm_ids <- rownames(pm)
if (is.null(pm_ids) || any(is.na(pm_ids) | trimws(pm_ids) == "")) {
  stop("SIAMCAT pred_matrix(sc_obj) has missing or empty rownames (Rule 1)")
}
if (anyDuplicated(pm_ids) != 0) {
  stop("Duplicate sample_id rownames detected in SIAMCAT pred_matrix(sc_obj) (Rule 1)")
}

# Fail-closed sample_id alignment between pred_matrix and metadata
missing_in_meta <- setdiff(pm_ids, meta$sample_id)
missing_in_pm   <- setdiff(meta$sample_id, pm_ids)
if (!allow_subset && (length(missing_in_meta) > 0 || length(missing_in_pm) > 0)) {
  stop(sprintf(
    "Unmatched sample_id values between pred_matrix and target_metadata.csv (in pred_matrix only: %d; in metadata only: %d). Resolve upstream or pass --allow-subset to record an explicit subsetting step (Rule 1)",
    length(missing_in_meta), length(missing_in_pm)
  ))
}
common_ids <- intersect(pm_ids, meta$sample_id)
if (length(common_ids) == 0) {
  stop("No overlapping sample_id values between SIAMCAT pred_matrix and target_metadata.csv (Rule 1)")
}
if (allow_subset && (length(missing_in_meta) > 0 || length(missing_in_pm) > 0)) {
  message(sprintf(
    "[--allow-subset] Retained %d matched specimens; excluded %d pred_matrix-only ID(s) [%s] and %d metadata-only ID(s) [%s].",
    length(common_ids),
    length(missing_in_meta), paste(sort(missing_in_meta), collapse = ","),
    length(missing_in_pm), paste(sort(missing_in_pm), collapse = ",")
  ))
}

pm   <- pm[common_ids, , drop = FALSE]
meta <- meta[match(common_ids, meta$sample_id), , drop = FALSE]

# Rule 2: binary outcome_ibd constant within participant_id
y_num <- suppressWarnings(as.numeric(meta$outcome_ibd))
if (any(!is.finite(y_num)) || !all(y_num %in% c(0, 1))) {
  stop("Invalid or non-binary outcome_ibd values detected in target_metadata.csv (Rule 2)")
}
meta$outcome_ibd <- as.integer(y_num)
label_nunique <- tapply(meta$outcome_ibd, meta$participant_id, function(v) length(unique(v)))
if (any(label_nunique != 1)) {
  stop("Conflicting outcome_ibd labels within participant_id violating constant_within_participant (Rule 2)")
}

# Rule 3: finite probabilities strictly within [0, 1] (silent clipping prohibited)
pm_vals <- as.numeric(pm)
if (any(!is.finite(pm_vals)) || any(pm_vals < 0 | pm_vals > 1)) {
  stop("Non-finite or out-of-range probability outside [0, 1] in SIAMCAT pred_matrix; diagnose upstream without clipping (Rule 3)")
}

# Rule 5: contiguous 1..n_j retained_order per participant (and non-negative days_since_enrollment if present)
rord <- suppressWarnings(as.numeric(meta$retained_order))
if (any(!is.finite(rord)) || any(rord != floor(rord)) || any(rord < 1)) {
  stop("retained_order must contain positive integer values (Rule 5)")
}
meta$retained_order <- as.integer(rord)
ord_ok <- tapply(meta$retained_order, meta$participant_id, function(v) identical(sort(v), seq_len(length(v))))
if (!all(unlist(ord_ok))) {
  stop("Incomplete, tied, or non-contiguous retained_order (1..n_j) within participant_id (Rule 5)")
}
if ("days_since_enrollment" %in% colnames(meta)) {
  days <- suppressWarnings(as.numeric(meta$days_since_enrollment))
  if (any(!is.finite(days)) || any(days < 0)) {
    stop("days_since_enrollment must contain finite non-negative numbers (Rule 5)")
  }
}

# Build long-format Schema 1.1 prediction registry preserving full IEEE-754 double precision
n_runs <- ncol(pm)
pred_rows <- do.call(rbind, lapply(seq_len(n_runs), function(r) {
  data.frame(
    direction      = direction,
    model          = model_id,
    run_id         = r,
    sample_id      = common_ids,
    participant_id = meta$participant_id,
    outcome_ibd    = meta$outcome_ibd,
    probability    = formatC(as.numeric(pm[, r]), digits = 17, format = "g"),
    stringsAsFactors = FALSE
  )
}))

write.csv(pred_rows, file = out_preds, row.names = FALSE)

# Build companion specimen-order table (including participant_id for cross-table verification)
target_name <- sub("^.*_to_", "", direction)
order_cols <- intersect(c("sample_id", "participant_id", "retained_order", "days_since_enrollment"), colnames(meta))
order_df <- data.frame(target = target_name, meta[, order_cols, drop = FALSE], stringsAsFactors = FALSE)
write.csv(order_df, file = out_order, row.names = FALSE)

message(sprintf(
  "Exported %d rows (%d specimens x %d runs) to %s and order table to %s [upstream_run_semantics=preaveraged_repeated_cv]",
  nrow(pred_rows), length(common_ids), n_runs, out_preds, out_order
))
