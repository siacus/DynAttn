# Leave California and one control out of each donor pool, fitting both
# targets independently on the same 37 states. Run with Rscript jackknife_scm.R.
suppressPackageStartupMessages(library(Synth))
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
root <- if (length(args)) normalizePath(args[1]) else dirname(normalizePath(script))
out <- file.path(root, "jackknife", "scm")
dir.create(out, recursive = TRUE, showWarnings = FALSE)
panel <- foreign::read.dta(file.path(root, "smoking.dta"))
panel$state <- as.character(panel$state)
states <- sort(unique(panel$state))
panel$state_id <- match(panel$state, states)
ca <- match("California", states)
origin <- 1988L
years <- 1970:2000
pre <- years <= origin
stopifnot(length(states) == 39L, !is.na(ca),
          identical(sort(unique(as.integer(panel$year))), years),
          all(table(panel$state_id, panel$year) == 1L))
sales <- matrix(NA_real_, length(years), length(states), dimnames = list(years, states))
sales[cbind(match(panel$year, years), panel$state_id)] <- panel$cigsale
stopifnot(all(is.finite(sales)))
train <- panel[panel$year <= origin, ]

estimate <- function(target, donors, held) {
  # Only pre-intervention records are available to the Synth optimizer.
  # Predictor windows, loss, optimizer and seed match causal_scm.R.
  prep <- dataprep(
    foo = train, predictors = c("lnincome", "age15to24", "retprice"),
    predictors.op = "mean", time.predictors.prior = 1980:origin,
    special.predictors = list(list("beer", 1984:origin, "mean"),
                              list("cigsale", origin, "mean"),
                              list("cigsale", 1980, "mean"),
                              list("cigsale", 1975, "mean")),
    dependent = "cigsale", unit.variable = "state_id",
    unit.names.variable = "state", time.variable = "year",
    treatment.identifier = target, controls.identifier = donors,
    time.optimize.ssr = years[pre], time.plot = years[pre])
  ids <- as.integer(colnames(prep$X0))
  stopifnot(length(ids) == 37L, setequal(ids, donors), !any(c(ca, held) %in% ids),
            identical(ids, as.integer(colnames(prep$Z0))),
            identical(as.integer(rownames(prep$Z0)), years[pre]),
            all(prep$Z0 == sales[pre, ids]), all(prep$Z1 == sales[pre, target]))
  set.seed(123)
  invisible(capture.output(fit <- synth(prep)))
  w <- as.numeric(fit$solution.w)
  v <- as.numeric(fit$solution.v)
  stopifnot(length(w) == length(ids), all(is.finite(w)), all(is.finite(v)),
            abs(sum(w) - 1) < 1e-4, min(w) >= -1e-6)
  pred <- as.numeric(sales[, ids] %*% w)
  gap <- sales[, target] - pred
  list(avg = mean(gap[!pre]),
       annual = data.frame(held_out = states[held], target = states[target],
                           year = years, actual = sales[, target], prediction = pred, gap = gap),
       weights = data.frame(held_out = states[held], target = states[target],
                            donor_id = ids, donor = states[ids], weight = w),
       predictors = data.frame(held_out = states[held], target = states[target],
                               predictor = rownames(prep$X1), weight = v))
}

fit_pair <- function(held) {
  donors <- setdiff(seq_along(states), c(ca, held))
  california <- estimate(ca, donors, held)
  control <- estimate(held, donors, held)
  stopifnot(identical(california$weights$donor, control$weights$donor))
  message(sprintf("%s   California %.5f   control %.5f", states[held], california$avg, control$avg))
  list(folds = data.frame(held_out = states[held], ca_gap = california$avg,
                          control_gap = control$avg),
       annual = rbind(california$annual, control$annual),
       weights = rbind(california$weights, control$weights),
       predictors = rbind(california$predictors, control$predictors))
}

held <- setdiff(seq_along(states), ca)
first <- fit_pair(held[1])
workers <- if (.Platform$OS.type == "windows") 1L else 2L
pairs <- c(list(first), parallel::mclapply(held[-1], fit_pair, mc.cores = workers))
stopifnot(length(pairs) == 38L, !any(vapply(pairs, inherits, logical(1), "try-error")))
for (key in c("annual", "weights", "predictors", "folds")) {
  frame <- do.call(rbind, lapply(pairs, "[[", key))
  write.csv(frame, file.path(out, paste0(key, ".csv")), row.names = FALSE)
}
metadata <- c(paste("Synth", packageVersion("Synth")), R.version.string,
              paste("smoking.dta MD5", tools::md5sum(file.path(root, "smoking.dta"))))
writeLines(metadata, file.path(out, "checks.txt"))
cat(metadata, sep = "\n")
