# Recreate the country inputs from the 1990 through July 2025 competition files.
suppressPackageStartupMessages(library(data.table))
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript prepare.R DATA_ROOT WORK_DIR")
data_root <- args[[1L]]
work <- args[[2L]]
out <- file.path(work, "countries")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
paths <- list.files(file.path(data_root, "cm_level_data", "updated_cm_data"),
                    pattern = "^updated_cm.*\\.parquet$", full.names = TRUE)
stopifnot(length(paths) == 36L)
panel <- rbindlist(lapply(paths, function(f) as.data.table(arrow::read_parquet(f))),
                   use.names = TRUE, fill = TRUE)
key <- fread(file.path(data_root, "identifier_data", "MatchingTable_VIEWS_Country_IDs.csv"),
             sep = ";", select = c("country_id", "name", "gwcode", "isoab", "month_end"))
stopifnot(!anyDuplicated(key$country_id), all(panel$country_id %in% key$country_id))
# Match prior identifiers to the most recent identifier for each ISO code.
key[, new_id := fifelse(month_end == max(month_end), country_id, NA_integer_), by = isoab]
key[, new_id := nafill(nafill(new_id, type = "locf"), type = "nocb"), by = isoab]
panel <- merge(panel, key[, .(country_id, new_id)], by = "country_id", all.x = TRUE)
panel[, country_id := new_id]
panel[, new_id := NULL]
panel[, outcome := rowSums(.SD, na.rm = TRUE), .SDcols = c("ged_ns","ged_os","ged_sb")]
panel[, date := seq(as.Date("1990-02-01"), by = "month", length.out = 427L)[month_id - 120L] - 1L]
setorder(panel, country_id, date)
country_ids <- sort(unique(panel[month_id == 547L, country_id]))
stopifnot(length(country_ids) == 191L)
columns <- setdiff(names(panel), c("country_id", "month_id", "date"))
columns <- columns[vapply(panel[, ..columns], is.numeric, logical(1))]
cols <- c("date", "month_id", columns)
for (cid in country_ids) {
  # Keep the source order for duplicated months until the reference series
  # and the observable history have been reconstructed in the Python step.
  unit <- panel[country_id == cid, ..cols]
  unit[, paste0("cas", 1:12) := shift(outcome, n = 1:12, type = "lead")]
  fwrite(unit, file.path(out, sprintf("country_%03d.csv", cid)))
}
fwrite(key[country_id %in% country_ids, .(country_id, name, gwcode)],
       file.path(work, "identifiers.csv"))
