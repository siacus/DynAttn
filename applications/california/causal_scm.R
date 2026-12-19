# Refit classical synthetic control at the intervention and holdout cutoffs.
suppressPackageStartupMessages(library(Synth))
args <- commandArgs(trailingOnly = TRUE)
script <- sub("^--file=", "", grep("^--file=", commandArgs(), value = TRUE)[1])
root <- if (length(args)) normalizePath(args[1]) else dirname(normalizePath(script))
out <- file.path(root, "donors")
dir.create(out, showWarnings = FALSE)
panel <- foreign::read.dta(file.path(root, "smoking.dta"))
panel$state <- as.character(panel$state)
states <- sort(unique(panel$state))
panel$state_id <- match(panel$state, states)
ca <- match("California", states)
stopifnot(length(states) == 39L, !is.na(ca))

for (origin in c(1988, 1984)) {
  dest <- file.path(out, paste0("scm_", origin, "_California"))
  prep <- dataprep(
    foo = panel, predictors = c("lnincome", "age15to24", "retprice"),
    predictors.op = "mean", time.predictors.prior = 1980:origin,
    special.predictors = list(list("beer", 1984:origin, "mean"),
                              list("cigsale", origin, "mean"),
                              list("cigsale", 1980, "mean"),
                              list("cigsale", 1975, "mean")),
    dependent = "cigsale", unit.variable = "state_id",
    unit.names.variable = "state", time.variable = "year",
    treatment.identifier = ca, controls.identifier = setdiff(seq_along(states), ca),
    time.optimize.ssr = 1970:origin, time.plot = 1970:2000)
  set.seed(123)
  fit <- synth(prep)
  w <- as.numeric(fit$solution.w)
  stopifnot(length(w) == 38L, all(is.finite(w)), abs(sum(w) - 1) < 1e-4)
  forecast <- data.frame(year = 1970:2000, actual = as.numeric(prep$Y1plot),
                         mean = as.numeric(prep$Y0plot %*% w))
  donors <- data.frame(donor = colnames(prep$X0), weight = w)
  predictors <- data.frame(predictor = rownames(prep$X1),
                           weight = as.numeric(fit$solution.v))
  write.csv(forecast, paste0(dest, ".csv"), row.names = FALSE)
  write.csv(donors, paste0(dest, "_weights.csv"), row.names = FALSE)
  write.csv(predictors, paste0(dest, "_predictors.csv"), row.names = FALSE)
}
writeLines(as.character(packageVersion("Synth")), file.path(out, "Synth_version.txt"))
