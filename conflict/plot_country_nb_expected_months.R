suppressPackageStartupMessages({library(sf);library(ggplot2);library(patchwork)})
sf_use_s2(FALSE)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript plot_country_nb_expected_months.R DATA_ROOT WORK_DIR")
out <- file.path(args[[2L]], "report")
d <- read.csv(file.path(out, "maps.csv"))
d$expected_months <- 12*d$predicted_exceedance_probability
d$observed_months <- 12*d$observed_exceedance_fraction
d$grey_zero_before_after <- d$train_mean_36 == 0 & d$test_mean_12 == 0
d$expected_months_display <- ifelse(d$grey_zero_before_after, NA_real_, d$expected_months)
d$observed_months_display <- ifelse(d$grey_zero_before_after, NA_real_, d$observed_months)
shp <- st_read(file.path(args[[1L]], 'identifier_data', 'cshapes_0.6', 'cshapes.shp'), quiet=TRUE)
shp <- shp[shp$GWEYEAR==2016 & shp$GWCODE>0,]
stopifnot(!anyDuplicated(shp$GWCODE),all(d$gwcode %in% shp$GWCODE))
shp <- st_make_valid(st_wrap_dateline(shp,options=c('WRAPDATELINE=YES','DATELINEOFFSET=180'),quiet=TRUE))
s <- st_transform(merge(shp,d,by.x='GWCODE',by.y='gwcode',all.x=TRUE,sort=FALSE),8857)
make_map <- function(field,title,subtitle) {
 ggplot(s)+geom_sf(aes(fill=.data[[field]]),colour='#888888',linewidth=.12)+
 coord_sf(datum=NA,expand=FALSE)+
 scale_fill_viridis_c(option='C',limits=c(0,12),breaks=seq(0,12,2),na.value='#dedede',name='Months above threshold (0–12)')+
 labs(title=title,subtitle=subtitle)+theme_void(base_size=12)+
 theme(plot.title=element_text(face='bold',size=16),plot.subtitle=element_text(size=11),legend.position='bottom',legend.key.width=grid::unit(1.5,'cm'),plot.margin=margin(10,10,10,10))
}
p1 <- make_map('expected_months_display','A. Predicted risk: expected number of months','Sum of 12 monthly NB exceedance probabilities · DynAttn with covariates')
p2 <- make_map('observed_months_display','B. Realized risk: observed number of months','Number of test months above the same country-specific threshold')
r <- cor(d$expected_months,d$observed_months)
rho <- cor(d$expected_months,d$observed_months,method='spearman')
fig <- (p1/p2)+plot_layout(guides='collect')+plot_annotation(
 title='Fast Forward · expected and observed exceedance months',
 subtitle=sprintf('August 2024–July 2025 · Correlations across all 119 eligible countries · Pearson r = %.3f · Spearman rho = %.3f',r,rho),
 caption='Same linear colour scale in both maps. Threshold = floor(mean fatalities in the last 36 training months) + 1.\nEligible: any positive in full training through July 2024. Grey: zero fatalities in both pre (36 months) and post (12 months),\nexcluded countries, or outside benchmark. Display masking only; correlations retain all 119 eligible countries.\nOutcome: conflict fatalities. CShapes 0.6 (2016 boundaries). Correlation measures association, not calibration.',
 theme=theme(plot.title=element_text(size=19,face='bold'),plot.subtitle=element_text(size=12),plot.caption=element_text(size=9,hjust=0)))
fig <- fig & theme(legend.position='bottom')
for(ext in c('png','pdf')) ggsave(file.path(out,paste0('country_nb_expected_observed_months.',ext)),fig,width=12,height=11,dpi=160,bg='white',device=if(ext=='pdf') cairo_pdf else 'png')
write.csv(d[,c('country_id','name','threshold','expected_months','observed_months','grey_zero_before_after')],file.path(out,'expected_observed_months.csv'),row.names=FALSE)

cat('Countries newly grey:',sum(d$grey_zero_before_after),'\n')
