suppressPackageStartupMessages({library(sf);library(ggplot2);library(patchwork);library(jsonlite)})
sf_use_s2(FALSE)
args <- commandArgs(trailingOnly = TRUE)
if (length(args) != 2L) stop("Usage: Rscript plot_country_nb_severity.R DATA_ROOT WORK_DIR")
out <- file.path(args[[2L]], "report")
d <- read.csv(file.path(out, "maps.csv"))
meta <- fromJSON(file.path(out,'severity_summary.json'))
d$predicted_display <- factor(ifelse(d$grey_zero_before_after, NA, d$predicted_class),levels=0:4,labels=meta$labels)
d$observed_display <- factor(ifelse(d$grey_zero_before_after, NA, d$observed_class),levels=0:4,labels=meta$labels)
shp <- st_read(file.path(args[[1L]], 'identifier_data', 'cshapes_0.6', 'cshapes.shp'), quiet=TRUE)
shp <- shp[shp$GWEYEAR==2016 & shp$GWCODE>0,]
stopifnot(!anyDuplicated(shp$GWCODE),all(d$gwcode %in% shp$GWCODE))
shp <- st_make_valid(st_wrap_dateline(shp,options=c('WRAPDATELINE=YES','DATELINEOFFSET=180'),quiet=TRUE))
s <- st_transform(merge(shp,d,by.x='GWCODE',by.y='gwcode',all.x=TRUE,sort=FALSE),8857)
make_map <- function(field,title,subtitle) {
 ggplot(s)+geom_sf(fill='#bdbdbd',colour='#888888',linewidth=.12)+geom_sf(data=s[!is.na(s[[field]]),],aes(fill=.data[[field]]),colour='#888888',linewidth=.12)+
 coord_sf(datum=NA,expand=FALSE)+
 scale_fill_manual(values=c('#fff7ec','#fee8c8','#fdbb84','#e34a33','#7f0000'),limits=meta$labels,breaks=meta$labels,drop=FALSE,na.translate=FALSE,na.value='#bdbdbd',guide=guide_legend(nrow=2,byrow=TRUE,title.position='top'),name='Annual conflict fatalities · severity classes')+
 labs(title=title,subtitle=subtitle)+theme_void(base_size=12)+
 theme(plot.title=element_text(face='bold',size=16),plot.subtitle=element_text(size=11),legend.position='bottom',legend.key.width=grid::unit(1.5,'cm'),plot.margin=margin(10,10,10,10))
}
p1 <- make_map('predicted_display','A. Predicted severity: expected fatalities','Sum of 12 predictive means · DynAttn NB with covariates')
p2 <- make_map('observed_display','B. Realized severity: observed fatalities','Total fatalities during the same 12 test months')
p1 <- p1 + guides(fill='none')
fig <- (p1/p2)+plot_layout(guides='collect')+plot_annotation(
 title='Fast Forward · predicted and realized conflict severity',
 subtitle=sprintf('August 2024–July 2025 · raw annual totals, 119 countries · Pearson r = %.3f · Spearman rho = %.3f',meta$pearson,meta$spearman),
 caption=sprintf('Shared class boundaries: training quartiles of annualized fatalities (12 × last-36-month mean), among 80 positive countries.\nEligible: 119 countries with any positive in full training. Grey: zero in both pre (36 months) and post (12 months), or excluded.\nCorrelations use raw totals across all 119 eligible countries. Exact class agreement: %.1f%%. Legend limits rounded.\nOutcome: conflict fatalities. CShapes 0.6 (2016 boundaries).', 100 * meta$exact_class_agreement),
 theme=theme(plot.title=element_text(size=19,face='bold'),plot.subtitle=element_text(size=11),plot.caption=element_text(size=9,hjust=0)))
fig <- fig & theme(legend.position='bottom',legend.key.width=grid::unit(.65,'cm'),legend.text=element_text(size=10))
for(ext in c('png','pdf')) ggsave(file.path(out,paste0('country_nb_severity_maps.',ext)),fig,width=12,height=11,dpi=160,bg='white',device=if(ext=='pdf') cairo_pdf else 'png')
