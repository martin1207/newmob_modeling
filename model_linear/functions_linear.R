# ══════════════════════════════════════════════════════════════════════════════
# functions_linear.R
# Equivalent R de funtion_linear.py
# Packages requis : nlme, MuMIn, clubSandwich
# ══════════════════════════════════════════════════════════════════════════════

suppressPackageStartupMessages({
  # lme4/lmerTest ne sont plus utilisés : tous les modèles mixtes passent par nlme
  # (run_mixed_linear_panel délègue à run_mixed_linear_panel_ar avec ar_order = 0).
  if (!requireNamespace("MuMIn",     quietly = TRUE)) install.packages("MuMIn",     repos = "https://cloud.r-project.org")
  if (!requireNamespace("showtext",  quietly = TRUE)) install.packages("showtext",  repos = "https://cloud.r-project.org")
  if (!requireNamespace("sysfonts",  quietly = TRUE)) install.packages("sysfonts",  repos = "https://cloud.r-project.org")
  if (!requireNamespace("ggeffects", quietly = TRUE)) install.packages("ggeffects", repos = "https://cloud.r-project.org")
  library(MuMIn)      # r.squaredGLMM : R² marginal et conditionnel
  library(nlme)       # lme (+ corARMA) : tous les modèles mixtes
  library(ggplot2)    # diag_lme_assumptions
  library(patchwork)  # assemblage des panneaux de diag_lme_assumptions
})

# ── Labels LaTeX ──────────────────────────────────────────────────────────────
# Seule table de labels : variable R → texte d'affichage (sans LaTeX).
# Utilisée à la fois pour les β et pour les symboles de variables (x̃, 𝟙, x).
ID_LABELS <- c(
  "z_n_pedestrians"            = "N visible pedestrians < 15m",
  "z_n_ped_under_15m"         = "N ped < 15m",

  "z_n_cyclists"              = "N visible cyclists < 15m",
  "z_n_vru_ped_cyc"           = "N visible pedestrians + cyclists < 15m",

  "z_road_width_perp_m"        = "Road width (m)",
  "road_width_catmedium"       = "Medium road (6–12m, ref: wide)",
  "road_width_catnarrow"       = "Narrow road (<6m, ref: wide)",
  "z_n_elderly"                = "N elderly",
  "z_n_children"               = "N children",
  "z_n_running"                = "N visible running pedestrians < 15m",
  "z_hour"                     = "Hour",
  "z_age"                      = "Age",
  "distance_km"                = "Distance (km)",
  "genrefemale"                = "Female (ref : Male)",
  "genremale"                  = "Male (ref : Female)",
  "at_intersection1"           = "Intersection (ref : No)",
  "SURFACE_CONDITION_LABELWet" = "Wet surface",
  "SURFACE_CONDITION_LABELDry" = "Dry surface",
  "time_of_dayAfternoon"       = "Afternoon (ref : Morning)",
  "time_of_dayNight"           = "Evening/Night",
  "experience0.5-1"            = "Exp. 6mo--1yr",
  "experience1-2"              = "Exp. 1--2yr",
  "experience<0.5"             = "Exp. <6mo",
  "prop_vru_cyclist"            = "Prop. cyclist",
  "prop_vru_pedestrian"         = "Proportion of pedestrians <15m among VRUs",
  "z_prop_interaction_same_direction" = "\\% same",
  "z_prop_interaction_opposite_direction" = "\\% opposite",
  "z_prop_interaction_crossing"         = "\\% crossing",
  "is_afternoon"                        = "Afternoon (ref : Morning)",
  "is_park"                             = "Park (ref : other)",
  "is_square"                           = "Square (ref : other)",
  "mb_slope"                            = "$\\bar{slope}$",
  "mb_pct_opposite"                     = "$\\overline{\\textrm{\\%}}$",
  "mb_ped"                              = "$\\overline{\\textrm{N ped < 15m}}$",
  "mb_slope"                            = "$\\overline{\\textrm{slope signed pct}}$"
)

# ── Ordre d'affichage préféré pour les graphes marginaux ─────────────────────
PLOT_VAR_ORDER <- c(
  "genremale", "genrefemale",
  "z_prop_interaction_same_direction",
  "z_n_cyclists",
  "z_n_pedestrians",
  "z_n_running",
  "is_afternoon",
  "at_intersection", "at_intersection1"
)

# Texte d'affichage pour un nom R — lookup dans ID_LABELS, sinon auto-génération.
.id_text <- function(nm) {
  if (nm %in% names(ID_LABELS)) return(ID_LABELS[[nm]])
  clean <- sub("TRUE$", "", nm)
  clean <- sub("^z_",   "", clean)
  clean <- sub("^is_",  "", clean)
  clean <- gsub("_",    " ", clean)
  paste0(toupper(substr(clean, 1, 1)), substr(clean, 2, nchar(clean)))
}

# ══════════════════════════════════════════════════════════════════════════════
# VITESSE CIBLE DES MODÈLES
# ══════════════════════════════════════════════════════════════════════════════
# Les modèles travaillent sur des noms de colonnes CANONIQUES, indépendants de
# la variante de vitesse utilisée :
#     speed_t   = vitesse à t      speed_t0 = vitesse initiale du trajet
#     speed_t1  = vitesse à t+1 s  (= variable dépendante)
# Ces colonnes sont créées par la cellule « CHOIX DE LA VITESSE » en tête de
# escooter_linear_speed_R.ipynb, qui y recopie la variante choisie
# (speed_kmh_kalman_filt* = filtrée causale, ou speed_kmh_kalman_rts* = lissée).
# Changer de variante ne demande donc AUCUNE modification ici.
#
# Le garde `!exists` laisse le notebook surcharger la cible avant le source().
if (!exists("SPEED_TARGET")) SPEED_TARGET <- "speed_t1"

# Suffixe des dossiers de résultats, pour que deux variantes de vitesse
# n'écrasent pas mutuellement leurs sorties. Défini par la cellule 0 du
# notebook (ex. "_filt") ; vide si functions_linear.R est utilisé seul.
if (!exists("OUT_SUFFIX")) OUT_SUFFIX <- ""

# β LaTeX (sans $) depuis un nom de paramètre R.
# Interactions A:B → β_{\text{A} × \text{B}} (× hors \text{}).
.name_to_beta <- function(nm) {
  if (nm == "(Intercept)") return("\\mu")
  if (nm == "z_speed_t")    return("\\theta")
  if (nm == "speed_t0") return("b_0")
  if (nm == "speed_t")    return("\\rho")

  if (nm == "z_speed_t0") return("b_0")

  if (grepl(":", nm)) {
    parts  <- strsplit(nm, ":")[[1]]
    cleans <- sapply(parts, .id_text)
    return(paste0("\\beta_{",
                  paste(paste0("\\text{", cleans, "}"), collapse = " \\times "),
                  "}"))
  }
  paste0("\\beta_{\\text{", .id_text(nm), "}}")
}

# Seuil de dof en dessous duquel l'approximation de Satterthwaite n'est plus
# fiable (Tipton 2015 ; Bell & McCaffrey 2002 ; Pustejovsky & Tipton 2018, p. 14).
.DF_SATT_MIN <- 5

# ── SE cluster-robustes CR2 (clubSandwich) au format params_df ────────────────
# Renvoie un data.frame avec mêmes colonnes que summary()$coefficients
# (Estimate / Std. Error / df / t value / Pr(>|t|)) mais SE/t/p cluster-robustes
# CR2 + dof de Satterthwaite, clusterisées par `cluster_col`. Estimations
# inchangées. Repli (avec warning) sur le modèle si clubSandwich indisponible.
.robust_params_df <- function(fit, cluster_col = "rider_id") {
  if (!requireNamespace("clubSandwich", quietly = TRUE)) {
    warning("clubSandwich absent → colonnes robustes omises"); return(NULL)
  }
  d  <- tryCatch(nlme::getData(fit), error = function(e) NULL)
  if (is.null(d)) d <- tryCatch(model.frame(fit), error = function(e) NULL)
  cl <- if (!is.null(d) && cluster_col %in% names(d)) d[[cluster_col]] else NULL
  ct <- tryCatch(
    clubSandwich::coef_test(fit, vcov = "CR2", cluster = cl, test = "Satterthwaite"),
    error = function(e) { warning(sprintf("coef_test CR2 échoué (%s) → colonnes robustes omises",
                                          conditionMessage(e))); NULL })
  if (is.null(ct)) return(NULL)
  tab <- as.data.frame(ct)
  nm  <- if ("Coef" %in% names(tab)) as.character(tab$Coef) else rownames(tab)
  dfv <- if ("df_Satt" %in% names(tab)) tab$df_Satt else tab$df
  pv  <- if ("p_Satt" %in% names(tab)) tab$p_Satt else if ("p_val" %in% names(tab)) tab$p_val else NA
  out <- data.frame(Estimate = tab$beta, `Std. Error` = tab$SE, df = dfv,
                    `t value` = tab$tstat, `Pr(>|t|)` = pv,
                    check.names = FALSE, row.names = nm)
  attr(out, "n_clusters") <- length(unique(cl)); attr(out, "cluster_col") <- cluster_col
  out
}

# Fusionne les colonnes robustes (SE_CR2, t_CR2, df_CR2, p_CR2) dans le CSV params.
.merge_robust_csv <- function(params_df, robust_df) {
  out <- as.data.frame(params_df)
  if (!is.null(robust_df)) {
    m <- match(rownames(out), rownames(robust_df))
    out[["SE_CR2"]] <- robust_df[["Std. Error"]][m]
    out[["t_CR2"]]  <- robust_df[["t value"]][m]
    out[["df_CR2"]] <- robust_df[["df"]][m]
    out[["p_CR2"]]  <- robust_df[["Pr(>|t|)"]][m]
  }
  out
}

# ── Utilitaires internes ──────────────────────────────────────────────────────
.get_out_dir <- function(model_name) {
  base <- file.path("model_results_linear", paste0(model_name, OUT_SUFFIX))
  if (!dir.exists(base)) return(base)
  i <- 2
  while (dir.exists(paste0(base, "_v", i))) i <- i + 1
  paste0(base, "_v", i)
}

# ── Marginal means plot ───────────────────────────────────────────────────────
# Produit un graphique par variable significative (p < alpha) :
#   • Variables z_* (continues standardisées) : courbe prédite sur [-2, 2] SD,
#     axe x re-transformé en unités originales (z * sd + mean)
#   • Autres variables numériques             : courbe sur [min, max]
#   • Variables binaires / facteurs           : points par modalité
# Les autres prédicteurs sont fixés à leur moyenne (0 pour les z_vars).
# Sauvegarde : <out_dir>/<model_name>_marginal_<varname>.pdf
.plot_marginal_means <- function(fit, params_df, data, model_name,
                                 out_dir, alpha = 0.05, is_mixed = FALSE,
                                 raw_data = NULL) {
  # raw_data : df_est complet (toutes colonnes), utilisé pour récupérer les
  # colonnes originales (non standardisées) des z_* variables
  if (is.null(raw_data)) raw_data <- data

  if (!requireNamespace("ggplot2", quietly = TRUE))
    stop("ggplot2 requis pour .plot_marginal_means")

  # ── Police LaTeX (EB Garamond via showtext) ───────────────────────────────
  use_latex_font <- FALSE
  if (requireNamespace("showtext", quietly = TRUE) &&
      requireNamespace("sysfonts", quietly = TRUE)) {
    tryCatch({
      sysfonts::font_add_google("EB Garamond", "ebgaramond")
      showtext::showtext_auto()
      use_latex_font <- TRUE
    }, error = function(e) {
      message("showtext: police EB Garamond non chargée — police système utilisée")
    })
  }
  base_family <- if (use_latex_font) "ebgaramond" else "serif"

  # ── Thème publication ────────────────────────────────────────────────────
  theme_latex <- ggplot2::theme_bw(base_size = 16, base_family = base_family) +
    ggplot2::theme(
      plot.title       = ggplot2::element_text(size = 18, face = "bold",
                                               margin = ggplot2::margin(b = 4)),
      plot.subtitle    = ggplot2::element_text(size = 14, color = "grey30",
                                               margin = ggplot2::margin(b = 8)),
      axis.title       = ggplot2::element_text(size = 16),
      axis.text        = ggplot2::element_text(size = 14, color = "grey20"),
      panel.grid.major = ggplot2::element_line(color = "grey90", linewidth = 0.4),
      panel.grid.minor = ggplot2::element_blank(),
      panel.border     = ggplot2::element_rect(color = "grey60", linewidth = 0.6),
      plot.margin      = ggplot2::margin(8, 12, 8, 8)
    )

  # p-value column name varies between lm and lmer outputs
  pvcol <- intersect(c("Pr(>|t|)", "Pr(>|z|)"), colnames(params_df))[1]
  if (is.na(pvcol)) return(invisible(NULL))

  # Significant fixed effects (exclude intercept)
  sig_rows <- rownames(params_df)[
    !grepl("Intercept", rownames(params_df)) 
  ]
  if (length(sig_rows) == 0) {
    message(sprintf("[%s] Aucune variable significative (alpha=%.2f) — pas de graphique.", model_name, alpha))
    return(invisible(NULL))
  }

  # Fixed-effects vcov & design matrix helper
  vc_fix <- if (is_mixed) as.matrix(vcov(fit)) else vcov(fit)

  # Build baseline row: means of numeric cols, ref level for factors
  num_cols  <- names(data)[sapply(data, is.numeric)]
  fac_cols  <- names(data)[sapply(data, function(x) is.factor(x) || is.character(x))]
  baseline  <- as.data.frame(lapply(names(data), function(nm) {
    if (nm %in% num_cols) mean(data[[nm]], na.rm = TRUE)
    else                  data[[nm]][1]          # first obs = reference
  }), stringsAsFactors = FALSE)
  names(baseline) <- names(data)

  # Force z_* baseline to 0 (standardised → mean = 0)
  z_cols <- grep("^z_", names(baseline), value = TRUE)
  for (zc in z_cols) if (zc %in% names(baseline)) baseline[[zc]] <- 0

  if (!requireNamespace("patchwork", quietly = TRUE)) {
    message("Installation de patchwork...")
    install.packages("patchwork", repos = "https://cloud.r-project.org")
  }

  plot_list <- list()   # collecte tous les ggplots

  for (var in sig_rows) {

    # Identify the raw column name :
    #   1. z_foo  → foo  (cherche dans raw_data pour avoir la colonne originale)
    #   2. exact match in data
    #   3. factor dummy : "at_intersection1" → "at_intersection" (longest prefix match)
    raw_col <- if (grepl("^z_", var) && sub("^z_", "", var) %in% names(raw_data))
                 sub("^z_", "", var)
               else if (var %in% names(data)) var
               else {
                 candidates <- names(data)[sapply(names(data), function(nm)
                   startsWith(var, nm) && nchar(var) > nchar(nm))]
                 if (length(candidates) > 0)
                   candidates[which.max(nchar(candidates))]
                 else NA_character_
               }

    ref_col_data  <- if (!is.na(raw_col) && raw_col %in% names(raw_data)) raw_data[[raw_col]]
                     else if (!is.na(raw_col) && raw_col %in% names(data)) data[[raw_col]]
                     else NULL
    is_binary     <- !is.null(ref_col_data) &&
                     all(ref_col_data %in% c(0, 1, NA), na.rm = TRUE)
    is_factor_var <- !is.null(ref_col_data) &&
                     (is.factor(ref_col_data) || is.character(ref_col_data))

    # ── Build prediction grid ──────────────────────────────────────────────
    x_display <- NULL   # sera défini dans le bloc continu si nécessaire
    # colonne à utiliser dans le grid : toujours raw_col si disponible dans data
    col_in_data <- if (!is.na(raw_col) && raw_col %in% names(data)) raw_col else var
    if (is_binary || is_factor_var) {
      levs <- if (is_factor_var) sort(unique(as.character(ref_col_data))) else c(0, 1)

      # Récupérer les levels exacts depuis les données du modèle
      col_levels <- if (col_in_data %in% names(data) && is.factor(data[[col_in_data]]))
                      levels(data[[col_in_data]])
                    else if (!is.null(ref_col_data))
                      sort(unique(as.character(ref_col_data)))
                    else levs

      grid <- do.call(rbind, lapply(levs, function(lv) {
        row <- baseline
        row[[col_in_data]] <- factor(lv, levels = col_levels)
        row
      }))
      x_var  <- col_in_data
      x_lab  <- .id_text(var)
      is_cat <- TRUE
    } else {
      n_pts <- 60

      is_z_var <- grepl("^z_", var) && !is.na(raw_col) && raw_col %in% names(raw_data)

      if (is_z_var) {
        # Plage = range complet de la variable originale depuis raw_data
        raw_mean  <- mean(raw_data[[raw_col]], na.rm = TRUE)
        raw_sd    <- sd(raw_data[[raw_col]],   na.rm = TRUE)
        rng_orig  <- range(raw_data[[raw_col]], na.rm = TRUE)
        orig_vals <- seq(rng_orig[1], rng_orig[2], length.out = n_pts)
        z_vals    <- (orig_vals - raw_mean) / raw_sd
        x_display <- orig_vals
        x_lab     <- .id_text(var)
        grid <- do.call(rbind, lapply(z_vals, function(v) {
          row <- baseline
          row[[var]] <- v
          row
        }))
      } else {
        col_for_range <- if (!is.na(raw_col) && raw_col %in% names(data)) raw_col else
                         if (var %in% names(data)) var else NA_character_
        if (is.na(col_for_range) || !any(is.finite(data[[col_for_range]]))) {
          message(sprintf("[%s] ⚠ '%s' : plage non finie — graphique ignoré.", model_name, var))
          next
        }
        orig_vals <- seq(min(data[[col_for_range]], na.rm = TRUE),
                         max(data[[col_for_range]], na.rm = TRUE),
                         length.out = n_pts)
        x_display <- orig_vals
        x_lab     <- .id_text(var)
        grid <- do.call(rbind, lapply(orig_vals, function(v) {
          row <- baseline
          row[[var]] <- v
          row
        }))
      }
      x_var  <- var
      is_cat <- FALSE
    }

    # ── Prédiction + IC (méthode delta) + IP (ggeffects) ────────────────────────
      tryCatch({
        if (is_mixed) {
          # nlme::lme → prédiction population via level = 0 ; lme4 → re.form = NA
          if (inherits(fit, "lme")) {
            pred_vals <- predict(fit, newdata = grid, level = 0)
          } else {
            pred_vals <- predict(fit, newdata = grid, re.form = NA)
          }
        } else {
          pred_vals <- predict(fit, newdata = grid)
        }

        # IC via méthode delta (effets fixes uniquement)
        fx_form <- if (inherits(fit, "lme")) formula(fit) else formula(fit, fixed.only = TRUE)
        X       <- model.matrix(fx_form, data = grid)
        vc_fix  <- as.matrix(vcov(fit))
        common  <- intersect(colnames(X), colnames(vc_fix))
        X_sub   <- X[, common, drop = FALSE]
        vc_sub  <- vc_fix[common, common, drop = FALSE]
        var_ci  <- pmax(0, diag(X_sub %*% vc_sub %*% t(X_sub)))
        ci_lo   <- pred_vals - 1.96 * sqrt(var_ci)
        ci_hi   <- pred_vals + 1.96 * sqrt(var_ci)

        # IP pour une nouvelle observation d'un nouveau groupe (rider + trip) :
        #   se_PI = sqrt(var_IC_fixes + σ²_ε + σ²_rider + σ²_trip + ...)
        # Composants aléatoires : StdDev nlme ; repli lme4 si un merMod est passé
        # de l'extérieur (plus produit par ce fichier).
        if (is_mixed) {
          var_resid <- sigma(fit)^2
          if (inherits(fit, "lme")) {
            # nlme : StdDev des effets aléatoires = toutes les valeurs sauf le résidu
            sds       <- suppressWarnings(as.numeric(nlme::VarCorr(fit)[, "StdDev"]))
            sds       <- sds[!is.na(sds)]
            var_ranef <- if (length(sds) > 1) sum(head(sds, -1)^2) else 0
          } else {
            var_ranef <- if (requireNamespace("lme4", quietly = TRUE))
              sum(sapply(lme4::VarCorr(fit),
                         function(vc) {
                           v <- diag(as.matrix(vc))
                           sum(v[is.finite(v) & v > 0])
                         })) else 0
          }
          se_pi <- sqrt(var_ci + var_resid + var_ranef)
        } else {
          pred_pi <- predict(fit, newdata = grid,
                             interval = "prediction", level = 0.95)
          se_pi   <- (pred_pi[, "upr"] - pred_vals) / 1.96
        }
        pi_lo  <- pred_vals - 1.96 * se_pi
        pi_hi  <- pred_vals + 1.96 * se_pi
        has_ci <- TRUE

        # Valeurs axe x
        x_plot <- if (!is_cat && !is.null(x_display)) x_display else grid[[x_var]]

        plot_df <- data.frame(
          x      = x_plot,
          fit    = pred_vals,
          ci_lwr = ci_lo,
          ci_upr = ci_hi,
          pi_lwr = pi_lo,
          pi_upr = pi_hi
        )

      # ── Graphique ──────────────────────────────────────────────────────────
      if (is_cat) {
        g <- ggplot2::ggplot(plot_df, ggplot2::aes(x = factor(x), y = fit)) +
          { if (has_ci)
              ggplot2::geom_errorbar(ggplot2::aes(ymin = pi_lwr, ymax = pi_upr),
                                     width = 0.25, color = "#6BA3C8", linewidth = 1.0, alpha = 0.5)
          } +
          { if (has_ci)
              ggplot2::geom_errorbar(ggplot2::aes(ymin = ci_lwr, ymax = ci_upr),
                                     width = 0.12, color = "#1A3A5C", linewidth = 0.7, alpha = 0.9)
          } +
          ggplot2::geom_point(size = 3.5, color = "#1A3A5C") +
          ggplot2::labs(title = NULL, subtitle = NULL,
                        x = x_lab, y = "Speed (km/h)",
                        caption = NULL) +
          ggplot2::coord_cartesian(ylim = c(0, 30)) +
          theme_latex
      } else {
        g <- ggplot2::ggplot(plot_df, ggplot2::aes(x = x, y = fit)) +
          { if (has_ci)
              ggplot2::geom_ribbon(ggplot2::aes(ymin = pi_lwr, ymax = pi_upr),
                                   fill = "#6BA3C8", alpha = 0.12)
          } +
          { if (has_ci)
              ggplot2::geom_ribbon(ggplot2::aes(ymin = ci_lwr, ymax = ci_upr),
                                   fill = "#1A3A5C", alpha = 0.25)
          } +
          ggplot2::geom_line(color = "#1A3A5C", linewidth = 1.1) +
          ggplot2::scale_x_continuous(n.breaks = 6) +
          ggplot2::scale_y_continuous(n.breaks = 6) +
          ggplot2::labs(title = NULL, subtitle = NULL,
                        x = x_lab, y = "Speed (km/h)",
                        caption = NULL) +
          ggplot2::coord_cartesian(ylim = c(0, 30)) +
          theme_latex
      }

      plot_list[[var]] <- g

    }, error = function(e) {
      message(sprintf("[%s] ⚠ Impossible de tracer '%s' : %s", model_name, var, conditionMessage(e)))
    })
  }

  if (length(plot_list) == 0) return(invisible(NULL))

  # ── Tri selon PLOT_VAR_ORDER (variables non listées vont à la fin) ───────────
  ordered_keys <- c(
    intersect(PLOT_VAR_ORDER, names(plot_list)),          # dans l'ordre voulu
    setdiff(names(plot_list), PLOT_VAR_ORDER)             # reste alphabétique
  )
  plot_list <- plot_list[ordered_keys]

  # ── Assemblage en une seule figure ──────────────────────────────────────────
  n_plots <- length(plot_list)
  ncols   <- min(3L, n_plots)
  nrows   <- ceiling(n_plots / ncols)

  combined <- patchwork::wrap_plots(plot_list, ncol = ncols)

  out_file <- file.path(out_dir, paste0(model_name, "_marginal_all.png"))
  ggplot2::ggsave(out_file, combined,
                  width  = ncols * 4.5,
                  height = nrows * 3.5,
                  device = "png", dpi = 300)
  message(sprintf("[%s] ✔ marginal plots → %s", model_name, basename(out_file)))

  invisible(NULL)
}

.sig_stars <- function(p) {
  ifelse(is.na(p), "",
  ifelse(p < 0.001, "",
  ifelse(p < 0.01,  "",
  ifelse(p < 0.05,  "", ""))))
}

.beta_label <- function(nm) paste0("$", .name_to_beta(nm), "$")

# ── Export LaTeX : tableau des paramètres ─────────────────────────────────────
# sigmas : liste de list(label=..., value=...) pour les écarts-types aléatoires
.params_to_latex <- function(params_df, model_name,
                              equation = NULL, sigmas = NULL, robust_df = NULL) {
  skip_patterns <- c("^sd_", "^cor_", "^sigma$", "^Residual$")
  has_rob <- !is.null(robust_df)

  eq_block <- if (!is.null(equation)) {
    paste0("\\ The final expression for the speed is \n", equation, "\n\n")
  } else ""

  lines <- c(
    eq_block,
    "\\begin{table}[h!]\\centering\\small",
    paste0("\\begin{tabular}{", if (has_rob) "lrrrrrrr" else "lrrrr", "}"),
    "\\hline\\hline",
    if (has_rob)
      paste0("Parameter & Value & Std. err. & $t$-stat. & $p$-value & ",
             "SE$_{\\text{CR2}}$ & df$_{\\text{Satt}}$ & $p_{\\text{CR2}}$ \\\\")
    else
      "Parameter & Value & Std. err. & $t$-stat. & $p$-value \\\\",
    "\\hline"
  )

  for (nm in rownames(params_df)) {
    if (any(sapply(skip_patterns, function(p) grepl(p, nm)))) next

    est <- params_df[nm, "Estimate"]
    se  <- params_df[nm, "Std. Error"]
    tv  <- params_df[nm, "t value"]
    pv  <- if ("Pr(>|t|)" %in% colnames(params_df)) params_df[nm, "Pr(>|t|)"] else NA

    sig  <- .sig_stars(pv)
    pstr <- if (is.na(pv)) "---" else sprintf("%.4f", pv)
    if (has_rob) {
      rse <- if (nm %in% rownames(robust_df)) robust_df[nm, "Std. Error"] else NA
      rdf <- if (nm %in% rownames(robust_df) && "df" %in% colnames(robust_df))
               robust_df[nm, "df"] else NA
      rpv <- if (nm %in% rownames(robust_df)) robust_df[nm, "Pr(>|t|)"]   else NA
      rse_str <- if (is.na(rse)) "---" else sprintf("%.4f", rse)
      # dof de Satterthwaite. Seuil de 4-5 : en dessous, l'approximation en petit
      # échantillon ne contrôle plus correctement l'erreur de type I, donc la
      # p-value n'est pas interprétable (Tipton 2015 ; Bell & McCaffrey 2002 ;
      # cf. Pustejovsky & Tipton 2018, p. 14). Signalé par un dagger.
      rdf_str <- if (is.na(rdf)) "---" else
                 sprintf("%.2f%s", rdf, if (rdf < .DF_SATT_MIN) "$^{\\dagger}$" else "")
      rp_str  <- if (is.na(rpv)) "---" else sprintf("%.4f%s", rpv, .sig_stars(rpv))
      lines <- c(lines,
        sprintf("%s & %.4f & %.4f & %.3f & %s%s & %s & %s & %s \\\\",
                .beta_label(nm), est, se, tv, pstr, sig, rse_str, rdf_str, rp_str))
    } else {
      lines <- c(lines,
        sprintf("%s & %.4f & %.4f & %.3f & %s%s \\\\",
                .beta_label(nm), est, se, tv, pstr, sig))
    }
  }

  # Bloc effets aléatoires (sigmas) en bas du tableau
  if (!is.null(sigmas) && length(sigmas) > 0) {
    lines <- c(lines, "\\hline")
    for (s in sigmas) {
      val_str <- if (is.na(s$value)) "---" else sprintf("%.4f km/h", s$value)
      tail_d  <- if (has_rob) "--- & --- & --- & --- & --- & ---" else "--- & --- & ---"
      lines <- c(lines, sprintf("%s & %s & %s \\\\", s$label, val_str, tail_d))
    }
  }

  lines <- c(lines,
    "\\hline\\hline",
    "\\end{tabular}",
    paste0("\\caption{Estimated parameters of the linear regression",
           " model predicting the speed",
           if (has_rob) paste0(" (model-based SE and cluster-robust CR2 SE with",
                               " Satterthwaite degrees of freedom, clustered by rider).",
                               " $^{\\dagger}$df$_{\\text{Satt}} < 5$: below approximately",
                               " four or five degrees of freedom the small-sample approximation",
                               " no longer adequately controls the Type~I error rate",
                               " \\citep{tipton2015, bellmccaffrey2002}, so the corresponding",
                               " $p_{\\text{CR2}}$ should not be interpreted in either direction")
           else "",
           ".}"),
    paste0("\\label{tab:", model_name, "_params}"),
    "\\end{table}"
  )
  paste(lines, collapse = "\n")
}

# ── Equation LaTeX du modèle ──────────────────────────────────────────────────
# Symbole de variable LaTeX : x̃ (z-score), 𝟙 (dummy factor), x (autre).
# Le texte du subscript vient de .id_text (ID_LABELS ou auto-génération).
.var_sym <- function(v) {
  text <- .id_text(v)
  if (grepl("^z_", v)) {
    paste0("\\tilde{x}_{\\text{", text, "}}")
  } else if (grepl("^(genre|time_of_day|experience|at_intersection|is_afternoon|WEATHER|LIGHTING|SURFACE|ZONE|VISUAL|RIDING|day_|season|month)", v)) {
    paste0("\\math{1}_{\\{\\text{", text, "}\\}}")
  } else {
    paste0("\\tilde{x}_{\\text{", text, "}}")
  }
}

.build_equation_latex <- function(params_df, mixed = FALSE, panel_cols = NULL) {
  skip_patterns <- c("^sd_", "^cor_", "^sigma$", "^Residual$")
  nms <- rownames(params_df)
  nms <- nms[!sapply(nms, function(n)
    any(sapply(skip_patterns, function(p) grepl(p, n))))]

  lhs <- if (mixed) "\\hat{y}_{it}" else "\\hat{y}"

  terms <- character(0)
  for (nm in nms) {
    blbl <- .name_to_beta(nm)
    if (nm == "(Intercept)") {
      terms <- c(terms, blbl)
    } else if (grepl(":", nm)) {
      parts <- strsplit(nm, ":")[[1]]
      xsym  <- paste(sapply(parts, .var_sym), collapse = " \\cdot ")
      terms <- c(terms, paste0(blbl, " \\cdot ", xsym))
    } else {
      terms <- c(terms, paste0(blbl, " \\cdot ", .var_sym(nm)))
    }
  }

  if (mixed) {
  # u_i
    terms <- c(terms, "u_i \\quad u_i \\sim \\mathcal{N}(0, \\sigma_{\\text{rider}}^2)")

    # autres effets aléatoires (u_j, u_k, ...)
    if (!is.null(panel_cols) && length(panel_cols) > 1) {
      for (idx in seq_along(panel_cols[-1])) {
        letter <- letters[idx + 9]  # j, k, ...
        lbl <- if (panel_cols[idx + 1] == "source") "trip" else panel_cols[idx + 1]
        terms <- c(terms,
          sprintf("u_%s \\quad u_%s \\sim \\mathcal{N}(0, \\sigma_{\\text{%s}}^2)",
                  letter, letter, lbl)
        )
      }
    }

    # epsilon
    terms <- c(terms,
      "\\varepsilon_{it} \\quad \\varepsilon_{it} \\sim \\mathcal{N}(0, \\sigma_{\\varepsilon}^2)"
    )
  } else {
    terms <- c(terms, "\\varepsilon")
  }

  lines <- c(
    "\\begin{align*}",
    paste0("  ", lhs, " &= ", terms[1], " \\\\")
  )
  for (t in terms[-c(1, length(terms))]) {
    lines <- c(lines, paste0("    &\\quad + ", t, " \\\\"))
  }
  lines <- c(lines,
    paste0("    &\\quad + ", terms[length(terms)]),
    "\\end{align*}"
  )
  paste(lines, collapse = "\n")
}

# ── Export LaTeX : tableau des statistiques du modèle ─────────────────────────
.stats_to_latex <- function(metrics, model_name) {
  lrt_p <- metrics$LRT_p
  sig   <- if (is.na(lrt_p)) "" else .sig_stars(lrt_p)

  # ── Comptages ────────────────────────────────────────────────────────────────
  rows <- list(
    c("$N_{\\text{obs}}$",    sprintf("%d", metrics$N)),
    c("$N_{\\text{riders}}$", if (!is.null(metrics$N_riders)) sprintf("%d", metrics$N_riders) else "---")
  )
  if (!is.null(metrics$extra_ns) && length(metrics$extra_ns) > 0) {
    for (pc in names(metrics$extra_ns)) {
      lbl <- if (pc == "source") "$N_{\\text{trips}}$" else sprintf("$N_{\\text{%s}}$", pc)
      rows <- c(rows, list(c(lbl, sprintf("%d", metrics$extra_ns[[pc]]))))
    }
  }

  # ── Log-vraisemblance et LRT global ─────────────────────────────────────────
  rows <- c(rows, list(
    c("$K$",                                       sprintf("%d",   metrics$K)),
    c("$\\mathcal{LL}(\\text{cst})$",              sprintf("%d",   round(metrics$LL_null))),
    c("$\\mathcal{LL}(\\hat{\\beta})$",            sprintf("%d",   round(metrics$LL_final))),
    c("%$\\bar{\\rho}^2$",                          sprintf("%.4f", metrics$rho2_bar)),
    c(sprintf("%% LRT $\\chi^2(%d)$ vs nul", metrics$LRT_df),
      sprintf("%% %.2f%s", metrics$LRT_stat, sig)),
    c("%% $p$-value LRT",
      if (is.na(lrt_p)) "%% ---" else sprintf("%% %.4f", lrt_p))
  ))

  # ── R² ───────────────────────────────────────────────────────────────────────
  # OLS : R² et R²_adj simples
  if (!is.null(metrics$r2)) {
    rows <- c(rows, list(
      c("$R^2$",        sprintf("%.4f", metrics$r2)),
      c("$\\bar{R}^2$", sprintf("%.4f", metrics$r2_adj))
    ))
  }
  # Mixte : Rm² et Rc² — formule complète (σ_rider, σ_trip, …) dans le label
  if (!is.null(metrics$r2_marginal)) {
    sig_parts <- c("\\sigma^2_f", "\\sigma^2_{\\text{rider}}")
    if (!is.null(metrics$extra_sigmas) && length(metrics$extra_sigmas) > 0) {
      for (pc in names(metrics$extra_sigmas)) {
        lbl <- if (pc == "source") "trip" else pc
        sig_parts <- c(sig_parts, sprintf("\\sigma^2_{\\text{%s}}", lbl))
      }
    }
    sig_parts <- c(sig_parts, "\\sigma^2_\\varepsilon")
    denom   <- paste(sig_parts, collapse = " + ")
    numer_c <- paste(sig_parts[-length(sig_parts)], collapse = " + ")
    rows <- c(rows, list(
      c(sprintf("$R^2_m = \\frac{\\sigma^2_f}{%s}$",  denom),
        sprintf("%.4f", metrics$r2_marginal)),
      c(sprintf("$R^2_c = \\frac{%s}{%s}$", numer_c, denom),
        sprintf("%.4f", metrics$r2_conditional))
    ))
  }

  # ── LRT effets aléatoires ────────────────────────────────────────────────────
  if (!is.null(metrics$sigma_rider)) {
    sigma_rid_p   <- if (!is.null(metrics$sigma_rider_p))   metrics$sigma_rider_p   else NA
    sigma_rid_lrt <- if (!is.null(metrics$sigma_rider_lrt)) metrics$sigma_rider_lrt else NA
    sig_re <- .sig_stars(sigma_rid_p)
    rows <- c(rows, list(
      c("LRT $\\chi^2(1)$ vs $\\sigma_{\\text{rider}}=0$",
        if (is.na(sigma_rid_lrt)) "---" else sprintf("%.2f%s", sigma_rid_lrt, sig_re)),
      c("$p$-value LRT $\\sigma_{\\text{rider}}=0$",
        if (is.na(sigma_rid_p)) "---" else sprintf("%.4f", sigma_rid_p))
    ))
    if (!is.null(metrics$extra_lrts) && length(metrics$extra_lrts) > 0) {
      for (pc in names(metrics$extra_lrts)) {
        lrt_info <- metrics$extra_lrts[[pc]]
        if (!is.null(lrt_info)) {
          sig_extra <- .sig_stars(lrt_info$p)
          lbl_lrt <- if (pc == "source") "LRT $\\chi^2(1)$ vs $\\sigma_{\\text{trip}}=0$"
                     else sprintf("LRT $\\chi^2(1)$ vs $\\sigma_{\\text{%s}}=0$", pc)
          lbl_p   <- if (pc == "source") "$p$-value LRT $\\sigma_{\\text{trip}}=0$"
                     else sprintf("$p$-value LRT $\\sigma_{\\text{%s}}=0$", pc)
          rows <- c(rows, list(
            c(lbl_lrt, if (is.na(lrt_info$lrt)) "---" else sprintf("%.2f%s", lrt_info$lrt, sig_extra)),
            c(lbl_p,   if (is.na(lrt_info$p))   "---" else sprintf("%.4f", lrt_info$p))
          ))
        }
      }
    }
  }

  # ── Corrélation temporelle AR(p) (modèles nlme::lme + corARMA) ───────────────
  if (!is.null(metrics$phi)) {
    ord <- if (!is.null(metrics$ar_order)) metrics$ar_order else length(metrics$phi)
    for (i in seq_along(metrics$phi)) {
      rows <- c(rows, list(c(
        sprintf("$\\varphi_{%d}$ (AR(%d))", i, ord),
        sprintf("%.4f", metrics$phi[i]))))
    }
  }

  lines <- c(
    "\\begin{table}[h!]\\centering\\small",
    "\\begin{tabular}{lr}",
    "\\hline\\hline",
    "Statistics & Value \\\\",
    "\\hline"
  )
  for (r in rows) lines <- c(lines, paste0(r[[1]], " & ", r[[2]], " \\\\"))
  lines <- c(lines,
    "\\hline\\hline",
    "\\end{tabular}",
    paste0("\\caption{Statistics of the linear mixed-effect model predicting the speed}"),
    paste0("\\label{tab:", model_name, "_stats}"),
    "\\end{table}"
  )
  paste(lines, collapse = "\n")
}

# ══════════════════════════════════════════════════════════════════════════════
# run_linear(df_est, rhs, model_name)
#
# Estime un modèle linéaire gaussien (OLS = MLE gaussien).
#   y = rhs + epsilon,  epsilon ~ N(0, sigma²)
#
# Arguments
#   df_est     : data.frame avec au moins la colonne SPEED_TARGET + les variables de rhs
#   rhs        : partie droite de la formule, ex. "z_n_pedestrians + genre_female"
#                Utilisez "1" pour le modèle nul (intercept seul).
#   model_name : identifiant du modèle (ex. "M1_pedestrians")
#
# Retour : liste(fit, params, metrics)
# ══════════════════════════════════════════════════════════════════════════════
run_linear <- function(df_est, rhs, model_name, ref = NULL) {
  # ref : résultat de run_linear(..., "1", "M0") pour comparer au même modèle
  #       constant global. Si NULL, un modèle constant est estimé localement.

  formula_obj  <- as.formula(paste(SPEED_TARGET, "~", rhs))

  vars_used <- unique(c(SPEED_TARGET, all.vars(formula_obj)))
  vars_used <- vars_used[vars_used %in% names(df_est)]
  data      <- df_est[, vars_used, drop = FALSE]
  for (cn in names(data)) {
    if (is.character(data[[cn]])) data[[cn]] <- factor(data[[cn]])
  }
  before    <- nrow(data)
  data      <- data[complete.cases(data), ]
  dropped   <- before - nrow(data)
  if (dropped > 0) message(sprintf("[%s] ⚠ %d lignes supprimées (NaN)", model_name, dropped))
  N <- nrow(data)

  # ── Estimation ────────────────────────────────────────────────────────────
  fit <- lm(formula_obj, data = data)

  ll <- as.numeric(logLik(fit))
  k  <- length(coef(fit)) + 1   # coefs + sigma

  # Modèle nul : externe (ref) ou estimé localement sur les mêmes données
  if (!is.null(ref)) {
    ll_null <- ref$metrics$LL_final
    k_null  <- ref$metrics$K
  } else {
    fit0    <- lm(as.formula(paste(SPEED_TARGET, "~ 1")), data = data)
    ll_null <- as.numeric(logLik(fit0))
    k_null  <- 2   # mu + sigma
  }

  # ── Métriques ─────────────────────────────────────────────────────────────
  rho2     <- 1 - ll / ll_null
  rho2_bar <- 1 - (ll - k) / ll_null
  aic_val  <- AIC(fit)
  bic_val  <- BIC(fit)
  lrt_stat <- -2 * (ll_null - ll)
  lrt_df   <- k - k_null
  lrt_p    <- if (lrt_df > 0) pchisq(lrt_stat, df = lrt_df, lower.tail = FALSE) else NA

  r2_val     <- summary(fit)$r.squared
  r2_adj_val <- summary(fit)$adj.r.squared

  sig_str <- if (!is.na(lrt_p) && lrt_p < 0.001) " ***" else
             if (!is.na(lrt_p) && lrt_p < 0.01)  " **"  else
             if (!is.na(lrt_p) && lrt_p < 0.05)  " *"   else " (n.s.)"

  cat(sprintf("\n%s\n", strrep("=", 65)))
  cat(sprintf("  Modèle cst      : LL=%.2f\n", ll_null))
  cat(sprintf("  Modèle principal: N=%d  K=%d  LL=%.2f\n", N, k, ll))
  cat(sprintf("  R²=%.4f  R²_adj=%.4f\n", r2_val, r2_adj_val))
  cat(sprintf("  rho²=%.4f  AIC=%.1f  BIC=%.1f\n", rho2, aic_val, bic_val))
  cat(sprintf("  LRT vs cst : chi²(%d)=%.2f  p=%.4f%s\n",
              lrt_df, lrt_stat, lrt_p, sig_str))
  cat(sprintf("%s\n", strrep("=", 65)))
  print(summary(fit)$coefficients)

  # ── Corrélations entre betas estimés (cov2cor sur vcov des effets fixes) ──
  cor_beta <- cov2cor(as.matrix(vcov(fit)))
  cor_beta[lower.tri(cor_beta, diag = TRUE)] <- NA
  idx_b <- which(!is.na(cor_beta), arr.ind = TRUE)
  if (nrow(idx_b) > 0) {
    cor_beta_pairs <- data.frame(
      var1 = rownames(cor_beta)[idx_b[, 1]],
      var2 = colnames(cor_beta)[idx_b[, 2]],
      r    = cor_beta[idx_b],
      stringsAsFactors = FALSE
    )
    cor_beta_pairs <- cor_beta_pairs[order(abs(cor_beta_pairs$r), decreasing = TRUE), ]
    cat(sprintf("\n  [%s] Corrélations entre betas estimés (ordre décroissant |r|) :\n", model_name))
    for (i in seq_len(nrow(cor_beta_pairs))) {
      flag <- if (abs(cor_beta_pairs$r[i]) > 0.7) "  ⚠ > 0.7" else ""
      cat(sprintf("    cor(%-30s, %-30s) = %+.3f%s\n",
                  cor_beta_pairs$var1[i], cor_beta_pairs$var2[i], cor_beta_pairs$r[i], flag))
    }
    cat("\n")
  }

  metrics <- list(
    Model    = model_name,
    N        = N,
    K        = k,
    LL_null  = round(ll_null,  2),
    LL_final = round(ll,       2),
    rho2     = round(rho2,     4),
    rho2_bar = round(rho2_bar, 4),
    r2       = round(r2_val,     4),
    r2_adj   = round(r2_adj_val, 4),
    AIC      = round(aic_val,  2),
    BIC      = round(bic_val,  2),
    LRT_stat = round(lrt_stat, 2),
    LRT_df   = lrt_df,
    LRT_p    = if (!is.na(lrt_p)) round(lrt_p, 4) else NA
  )

  # ── Sauvegarde ────────────────────────────────────────────────────────────
  out_dir   <- .get_out_dir(model_name)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  params_df <- as.data.frame(summary(fit)$coefficients)
  write.csv(params_df, file.path(out_dir, paste0(model_name, "_params.csv")))
  writeLines(.params_to_latex(params_df, model_name,
                              equation = .build_equation_latex(params_df, mixed = FALSE)),
             file.path(out_dir, paste0(model_name, "_params.tex")))
  writeLines(.stats_to_latex(metrics, model_name),
             file.path(out_dir, paste0(model_name, "_stats.tex")))
  .plot_marginal_means(fit, params_df, data, model_name, out_dir, is_mixed = FALSE, raw_data = df_est)

  invisible(list(fit = fit, params = params_df, metrics = metrics))
}

# ══════════════════════════════════════════════════════════════════════════════
# run_mixed_linear_panel(df_est, rhs, model_name, ...)
#   Modèle à intercepts aléatoires SANS structure temporelle. Depuis le passage
#   à nlme, ce n'est plus qu'un cas particulier de run_mixed_linear_panel_ar
#   (ar_order = 0) : même moteur, même sortie, mêmes fichiers. On délègue donc
#   plutôt que de dupliquer 200 lignes.
#
#   Deux différences avec l'ancienne implémentation lme4 :
#     • plusieurs niveaux de panel sont EMBOÎTÉS (~ 1 | a/b) et non croisés
#       ((1|a) + (1|b)). Identique ici, où les identifiants de trajet sont
#       uniques par rider, mais la formule affichée change.
#     • les LRT sur les variances (ex-`lmerTest::ranova`) sont obtenus en
#       réajustant explicitement chaque modèle nul (cf. run_mixed_linear_panel_ar).
# ══════════════════════════════════════════════════════════════════════════════
run_mixed_linear_panel <- function(df_est, rhs, model_name,
                                   panel_id_col = "rider_id",
                                   method = "ML",
                                   robust = TRUE, cluster_col = "rider_id",
                                   make_plots = TRUE, verbose = TRUE, save = TRUE) {
  run_mixed_linear_panel_ar(df_est, rhs, model_name,
                            panel_id_col = panel_id_col,
                            ar_order     = 0,
                            method       = method,
                            make_plots   = make_plots,
                            robust       = robust,
                            cluster_col  = cluster_col,
                            verbose      = verbose,
                            save         = save)
}

# ══════════════════════════════════════════════════════════════════════════════
# run_mixed_linear_panel_ar(df_est, rhs, model_name, ...)
#   Même sortie complète que run_mixed_linear_panel (console formatée, params.csv,
#   params.tex, stats.tex, plots marginaux, $metrics) mais avec nlme::lme +
#   corARMA(p = ar_order, q = 0) : corrélation temporelle AR(p) sur les résidus
#   intra-trajet. Utilisé pour M6 (AR1) et M6b (AR2).
# ══════════════════════════════════════════════════════════════════════════════
run_mixed_linear_panel_ar <- function(df_est, rhs, model_name,
                                      panel_id_col = c("rider_id", "source"),
                                      cor_id_col   = NULL,
                                      time_col     = "second",
                                      ar_order     = 1,
                                      method       = "ML",
                                      make_plots   = TRUE,
                                      robust = TRUE, cluster_col = "rider_id",
                                      verbose = TRUE, save = TRUE) {
  use_reml   <- identical(toupper(method), "REML")
  panel_cols <- panel_id_col
  # Groupes de la structure AR : par défaut identiques aux effets aléatoires.
  # cor_id_col permet de les découpler (ex. random ~1|rider_id mais AR blocquée
  # par trajet : panel_id_col="rider_id", cor_id_col=c("rider_id","source")).
  cor_cols   <- if (is.null(cor_id_col)) panel_cols else unique(c(panel_cols, cor_id_col))

  formula_obj <- as.formula(paste(SPEED_TARGET, "~", rhs))

  vars_used <- unique(c(SPEED_TARGET, panel_cols, cor_cols,
                        if (ar_order >= 1) time_col else NULL,
                        all.vars(as.formula(paste("~", rhs)))))
  vars_used <- vars_used[vars_used %in% names(df_est)]
  data      <- df_est[, vars_used, drop = FALSE]
  for (cn in names(data)) if (is.character(data[[cn]])) data[[cn]] <- factor(data[[cn]])
  before  <- nrow(data)
  data    <- data[complete.cases(data), ]
  dropped <- before - nrow(data)
  if (dropped > 0) message(sprintf("[%s] ⚠ %d lignes supprimées (NaN)", model_name, dropped))
  .ord_cols <- data[unique(c(panel_cols, cor_cols))]
  if (ar_order >= 1) .ord_cols <- c(.ord_cols, list(data[[time_col]]))
  data <- data[do.call(order, .ord_cols), ]

  N_obs    <- nrow(data)
  N_riders <- length(unique(data[[panel_cols[1]]]))

  # ── Structures aléatoire (emboîtée) et de corrélation AR(p) ─────────────────
  nested_grp  <- paste(panel_cols, collapse = "/")
  cor_grp     <- paste(cor_cols,   collapse = "/")
  ar_start    <- switch(as.character(ar_order), "0" = NULL, "1" = 0.8,
                        "2" = c(0.5, 0.2), rep(0.2, ar_order))
  # ar_order = 0 : aucune structure de corrélation (équivalent nlme d'un simple
  # modèle à intercepts aléatoires) -> run_mixed_linear_panel délègue ici.
  .cor_struct <- function(cgrp) {
    if (ar_order < 1) return(NULL)
    nlme::corARMA(ar_start, form = as.formula(paste("~", time_col, "|", cgrp)),
                  p = ar_order, q = 0)
  }

  # ── Garde-fou : corARMA exige un temps UNIQUE dans chaque groupe de l'AR ────
  # `second` repart à 0 à chaque trajet : si les groupes AR n'incluent pas la
  # colonne trajet, les temps sont dupliqués et nlme échoue avec un message
  # peu parlant ("covariate must have unique integer values within groups").
  .dup <- ar_order >= 1 && anyDuplicated(data[, c(cor_cols, time_col), drop = FALSE]) > 0
  if (.dup) {
    stop(sprintf(paste0("[%s] `%s` n'est pas unique dans les groupes AR (~ %s | %s).\n",
                        "  corARMA exige un temps unique par groupe. Ajoutez la colonne trajet\n",
                        "  aux groupes AR sans toucher aux effets aléatoires, p. ex. :\n",
                        "    panel_id_col = c(%s), cor_id_col = c(%s, \"source\")"),
                 model_name, time_col, time_col, cor_grp,
                 paste(sprintf('"%s"', panel_cols), collapse = ", "),
                 paste(sprintf('"%s"', panel_cols), collapse = ", ")), call. = FALSE)
  }
  ctrl        <- nlme::lmeControl(opt = "nlminb", maxIter = 300, msMaxIter = 300, returnObject = TRUE)
  reml_method <- if (use_reml) "REML" else "ML"

  fit_one <- function(grp, cgrp = cor_grp, meth = reml_method) {
    nlme::lme(formula_obj,
              random      = as.formula(paste("~ 1 |", grp)),
              correlation = .cor_struct(cgrp),
              data = data, method = meth, control = ctrl)
  }
  used_panel <- panel_cols
  fit <- if (length(panel_cols) == 1) fit_one(nested_grp) else
    tryCatch(fit_one(nested_grp), error = function(e) {
      # Repli utile UNIQUEMENT si la structure aléatoire est emboîtée : sinon on
      # refit à l'identique le modèle qui vient d'échouer.
      message(sprintf("[%s] emboîté non convergé (%s) → repli sur ~ 1 | %s",
                      model_name, conditionMessage(e), panel_cols[length(panel_cols)]))
      used_panel <<- panel_cols[length(panel_cols)]
      fit_one(used_panel)
    })

  phi <- if (ar_order < 1) numeric(0) else
           as.numeric(coef(fit$modelStruct$corStruct, unconstrained = FALSE))

  # ── Log-vraisemblance, ρ² et LRT vs nul (même structure RE + AR, β = μ) ──────
  # `ll` = log-vraisemblance de la méthode d'estimation (REML ou ML). Elle sert
  # aux comparaisons à effets fixes IDENTIQUES (AIC de M3, tests σ = 0).
  # Une vraisemblance REML n'est PAS comparable entre effets fixes différents
  # (Pinheiro & Bates 2000, §2.4.2) : le LRT contre le modèle nul (β = μ) et le
  # ρ² utilisent donc toujours la vraisemblance ML, obtenue par réajustement en
  # ML du même modèle quand l'estimation est en REML.
  ll <- as.numeric(logLik(fit)); k <- attr(logLik(fit), "df")
  fit_ml <- if (!use_reml) fit else tryCatch(
    fit_one(paste(used_panel, collapse = "/"), cor_grp, "ML"),
    error = function(e) NULL)
  ll_ml <- if (is.null(fit_ml)) NA_real_ else as.numeric(logLik(fit_ml))
  ll_null_ols <- as.numeric(logLik(lm(as.formula(paste(SPEED_TARGET, "~ 1")), data = data)))
  fit_null <- tryCatch(
    nlme::lme(as.formula(paste(SPEED_TARGET, "~ 1")),
              random      = as.formula(paste("~ 1 |", paste(used_panel, collapse = "/"))),
              correlation = .cor_struct(cor_grp),
              data = data, method = "ML", control = ctrl),
    error = function(e) NULL)
  if (!is.null(fit_null) && !is.na(ll_ml)) {
    ll_null <- as.numeric(logLik(fit_null)); k_null <- attr(logLik(fit_null), "df")
    lrt_stat <- -2 * (ll_null - ll_ml); lrt_df <- k - k_null
    lrt_p <- if (lrt_df > 0) pchisq(lrt_stat, df = lrt_df, lower.tail = FALSE) else NA
  } else { ll_null <- NA; lrt_stat <- NA; lrt_df <- NA; lrt_p <- NA }

  rho2     <- 1 - ll_ml / ll_null_ols
  rho2_bar <- 1 - (ll_ml - k) / ll_null_ols
  aic_val  <- AIC(fit); bic_val <- BIC(fit)

  sig_str <- if (!is.na(lrt_p) && lrt_p < 0.001) " ***" else
             if (!is.na(lrt_p) && lrt_p < 0.01)  " **"  else
             if (!is.na(lrt_p) && lrt_p < 0.05)  " *"   else " (n.s.)"

  # ── Écarts-types aléatoires (nlme::VarCorr : outer → inner → résidu) ─────────
  sds       <- suppressWarnings(as.numeric(nlme::VarCorr(fit)[, "StdDev"]))
  sds       <- sds[!is.na(sds)]
  sigma_eps <- sds[length(sds)]
  re_sds    <- sds[-length(sds)]
  sigma_rid <- re_sds[1]
  icc       <- sigma_rid^2 / (sum(re_sds^2) + sigma_eps^2)

  # ── LRT sur les variances aléatoires (σ=0) en GARDANT l'AR ───────────────────
  #    Équivalent nlme du ranova de M5. On refit chaque modèle nul (une variance
  #    retirée) en conservant EXACTEMENT la même structure AR :
  #      H0 σ_rider=0 : random ~1|innermost , AR groupée par innermost (trajet)
  #      H0 σ_pc=0    : random sur les niveaux restants , AR sur la forme nichée
  #    Tests au BORD (variance=0) ⇒ p-value chi²(1) NAÏVE (conservatrice), comme M5.
  #    Mêmes effets fixes ⇒ on compare dans la MÊME méthode que `ll` (REML vs
  #    REML ou ML vs ML) ; mélanger les deux rendrait le test sans objet.
  refit_ll <- function(rand_grp, cor_grp) tryCatch(as.numeric(logLik(
    nlme::lme(formula_obj,
              random      = as.formula(paste("~ 1 |", rand_grp)),
              correlation = .cor_struct(cor_grp),
              data = data, method = reml_method, control = ctrl))),
    error = function(e) NA_real_)

  sigma_rider_lrt <- NA; sigma_rider_p <- NA
  extra_sigmas <- list(); extra_ns <- list(); extra_lrts <- list()
  if (length(used_panel) == 1) {
    # H0 : sigma_rider = 0 avec un seul niveau aléatoire -> gls (mêmes AR + betas)
    ll_gls <- tryCatch(as.numeric(logLik(
      nlme::gls(formula_obj,
                correlation = .cor_struct(cor_grp),
                data = data, method = reml_method,
                control = nlme::glsControl(maxIter = 300, msMaxIter = 300, returnObject = TRUE)))),
      error = function(e) NA_real_)
    if (!is.na(ll_gls)) {
      sigma_rider_lrt <- round(max(0, -2 * (ll_gls - ll)), 2)
      sigma_rider_p   <- pchisq(sigma_rider_lrt, df = 1, lower.tail = FALSE)
    }
  }
  if (length(used_panel) > 1) {
    innermost <- used_panel[length(used_panel)]
    full_grp  <- paste(used_panel, collapse = "/")
    # H0 : σ_rider = 0 (retirer le 1er niveau ; AR groupée par l'innermost)
    ll_no_rider <- refit_ll(innermost, innermost)
    if (!is.na(ll_no_rider)) {
      sigma_rider_lrt <- round(max(0, -2 * (ll_no_rider - ll)), 2)
      sigma_rider_p   <- pchisq(sigma_rider_lrt, df = 1, lower.tail = FALSE)
    }
    # H0 : σ_pc = 0 pour chaque niveau supplémentaire (AR nichée conservée)
    for (j in seq_along(used_panel[-1])) {
      pc <- used_panel[j + 1]
      extra_sigmas[[pc]] <- if (length(re_sds) >= j + 1) round(re_sds[j + 1], 4) else NA
      extra_ns[[pc]]     <- length(unique(data[[pc]]))
      grp_keep <- paste(setdiff(used_panel, pc), collapse = "/")
      ll_no_pc <- refit_ll(grp_keep, full_grp)
      if (!is.na(ll_no_pc)) {
        st <- round(max(0, -2 * (ll_no_pc - ll)), 2)
        extra_lrts[[pc]] <- list(lrt = st, p = pchisq(st, df = 1, lower.tail = FALSE))
      } else {
        extra_lrts[[pc]] <- list(lrt = NA, p = NA)
      }
    }
  }

  # ── R² marginal / conditionnel (Nakagawa) ───────────────────────────────────
  r2 <- tryCatch(MuMIn::r.squaredGLMM(fit), error = function(e)
          matrix(NA, 1, 2, dimnames = list(NULL, c("R2m", "R2c"))))
  r2_marginal <- r2[1, "R2m"]; r2_conditional <- r2[1, "R2c"]

  # ── Table des paramètres au format lmer (pour .params_to_latex / plots) ──────
  tt <- summary(fit)$tTable
  params_df <- data.frame(
    Estimate     = tt[, "Value"],
    `Std. Error` = tt[, "Std.Error"],
    df           = tt[, "DF"],
    `t value`    = tt[, "t-value"],
    `Pr(>|t|)`   = tt[, "p-value"],
    check.names  = FALSE, row.names = rownames(tt)
  )

  robust_df <- if (isTRUE(robust)) .robust_params_df(fit, cluster_col) else NULL

  if (isTRUE(verbose)) {
  cat(sprintf("\n%s\n", strrep("=", 72)))
  cat(sprintf("  Mixed panel linear model%s: %s  [method: %s]\n",
              if (ar_order < 1) "" else sprintf(" + AR(%d)", ar_order),
              model_name, toupper(method)))
  cat(sprintf("  Panel: %s%s\n", paste(used_panel, collapse = " + "),
              if (ar_order < 1) "" else sprintf("  |  temps: %s", time_col)))
  cat(sprintf("  Riders=%d  Observations=%d\n", N_riders, N_obs))
  cat(sprintf("  sigma_%s=%.4f  sigma_eps=%.4f\n", used_panel[1], sigma_rid, sigma_eps))
  if (ar_order >= 1)
    cat(sprintf("  phi (AR%d) = %s\n", ar_order, paste(sprintf("%.4f", phi), collapse = ", ")))
  .st_trip <- if (!is.null(extra_lrts[["source"]])) extra_lrts[["source"]]$lrt else NA
  .sp_trip <- if (!is.null(extra_lrts[["source"]])) extra_lrts[["source"]]$p   else NA
  cat(sprintf("  LRT sigma_rider=0 : chi2(1)=%s (p=%s) | LRT sigma_trip=0 : chi2(1)=%s (p=%s)\n",
              ifelse(is.na(sigma_rider_lrt), "---", sprintf("%.2f", sigma_rider_lrt)),
              ifelse(is.na(sigma_rider_p),   "---", sprintf("%.4f", sigma_rider_p)),
              ifelse(is.na(.st_trip),        "---", sprintf("%.2f", .st_trip)),
              ifelse(is.na(.sp_trip),        "---", sprintf("%.4f", .sp_trip))))
  cat(sprintf("  Modèle nul      : LL=%s\n", if (is.na(ll_null)) "NA" else sprintf("%.2f", ll_null)))
  if (use_reml)
    cat(sprintf("  Modèle principal: K=%d  LL(REML)=%.2f  LL(ML, réajusté)=%s\n", k, ll,
                if (is.na(ll_ml)) "NA" else sprintf("%.2f", ll_ml)))
  else
    cat(sprintf("  Modèle principal: K=%d  LL=%.2f\n", k, ll))
  cat(sprintf("  Rm²=%.4f  Rc²=%.4f\n", r2_marginal, r2_conditional))
  cat(sprintf("  rho²=%.4f  AIC%s=%.1f  BIC=%.1f\n", rho2,
              if (use_reml) "(REML)" else "", aic_val, bic_val))
  cat(sprintf("  LRT vs nul (ML) : chi²(%s)=%s  p=%s%s\n",
              ifelse(is.na(lrt_df), "NA", lrt_df),
              ifelse(is.na(lrt_stat), "NA", sprintf("%.2f", lrt_stat)),
              ifelse(is.na(lrt_p), "NA", sprintf("%.4f", lrt_p)), sig_str))
  cat(sprintf("%s\n", strrep("=", 72)))
  print(params_df)

  # ── Tests cluster-robustes CR2 + dof de Satterthwaite ───────────────────────
  # Seuil de 4-5 dof : en dessous, l'approximation en petit échantillon ne
  # contrôle plus l'erreur de type I, la p-value n'est donc pas interprétable
  # (Tipton 2015 ; Bell & McCaffrey 2002 ; cf. Pustejovsky & Tipton 2018, p. 14).
  if (!is.null(robust_df)) {
    .flag <- robust_df[["df"]] < .DF_SATT_MIN
    cat(sprintf("\n  [%s] Tests cluster-robustes CR2 (cluster = %s, %s clusters) :\n",
                model_name, cluster_col, attr(robust_df, "n_clusters")))
    print(data.frame(
      `SE_CR2`    = round(robust_df[["Std. Error"]], 4),
      `df_Satt`   = round(robust_df[["df"]], 2),
      `t_CR2`     = round(robust_df[["t value"]], 3),
      `p_CR2`     = signif(robust_df[["Pr(>|t|)"]], 4),
      ` `         = ifelse(is.na(.flag), "", ifelse(.flag, "<- df < 5", "")),
      check.names = FALSE, row.names = rownames(robust_df)))
    if (any(.flag, na.rm = TRUE)) {
      cat(sprintf(paste0("  ⚠ df de Satterthwaite < %g pour : %s\n",
                         "    En dessous de ~4-5 dof l'approximation ne contrôle plus l'erreur\n",
                         "    de type I : ces p-values ne sont interprétables NI comme\n",
                         "    significatives NI comme non significatives.\n"),
                  .DF_SATT_MIN,
                  paste(rownames(robust_df)[which(.flag)], collapse = ", ")))
    }
  }

  # ── Corrélations entre betas estimés ────────────────────────────────────────
  cor_beta <- cov2cor(as.matrix(vcov(fit)))
  cor_beta[lower.tri(cor_beta, diag = TRUE)] <- NA
  idx_b <- which(!is.na(cor_beta), arr.ind = TRUE)
  if (nrow(idx_b) > 0) {
    cbp <- data.frame(var1 = rownames(cor_beta)[idx_b[, 1]],
                      var2 = colnames(cor_beta)[idx_b[, 2]],
                      r    = cor_beta[idx_b], stringsAsFactors = FALSE)
    cbp <- cbp[order(abs(cbp$r), decreasing = TRUE), ]
    cat(sprintf("\n  [%s] Corrélations entre betas estimés (|r| décroissant) :\n", model_name))
    for (i in seq_len(min(nrow(cbp), 15))) {
      flag <- if (abs(cbp$r[i]) > 0.7) "  ⚠ > 0.7" else ""
      cat(sprintf("    cor(%-28s, %-28s) = %+.3f%s\n", cbp$var1[i], cbp$var2[i], cbp$r[i], flag))
    }
    cat("\n")
  }
  }   # fin du bloc console (verbose)

  metrics <- list(
    Model = model_name, N = N_obs, N_riders = N_riders, K = k,
    method = reml_method,
    LL_null = round(ll_null_ols, 2), LL_final = round(ll, 2),
    LL_ML = if (is.na(ll_ml)) NA else round(ll_ml, 2),
    rho2 = round(rho2, 4), rho2_bar = round(rho2_bar, 4),
    AIC = round(aic_val, 2), BIC = round(bic_val, 2),
    LRT_stat = if (!is.na(lrt_stat)) round(lrt_stat, 2) else NA, LRT_df = lrt_df,
    LRT_p = if (!is.na(lrt_p)) round(lrt_p, 4) else NA,
    r2_marginal = round(r2_marginal, 4), r2_conditional = round(r2_conditional, 4),
    sigma_rider = round(sigma_rid, 4), sigma_eps = round(sigma_eps, 4), ICC = round(icc, 4),
    sigma_rider_lrt = sigma_rider_lrt,
    sigma_rider_p   = if (!is.na(sigma_rider_p)) round(sigma_rider_p, 4) else NA,
    extra_sigmas = extra_sigmas, extra_ns = extra_ns, extra_lrts = extra_lrts,
    phi = round(phi, 4), ar_order = ar_order
  )

  # ── Sauvegardes (params.csv, params.tex, stats.tex, plots) ──────────────────
  # save = FALSE : rien n'est écrit sur disque. Utile pour les boucles de
  # sélection (drop-one, comparaison de structures) qui refittent des dizaines
  # de modèles dont on ne veut que $metrics.
  if (isTRUE(save)) {
  out_dir <- .get_out_dir(model_name)
  dir.create(out_dir, recursive = TRUE, showWarnings = FALSE)
  write.csv(.merge_robust_csv(params_df, robust_df),
            file.path(out_dir, paste0(model_name, "_params.csv")))

  sigmas_list <- list(list(label = "$\\sigma_{\\text{rider}}$", value = metrics$sigma_rider))
  if (length(metrics$extra_sigmas) > 0) {
    for (pc in names(metrics$extra_sigmas)) {
      lbl <- if (pc == "source") "$\\sigma_{\\text{trip}}$" else sprintf("$\\sigma_{\\text{%s}}$", pc)
      sigmas_list <- c(sigmas_list, list(list(label = lbl, value = metrics$extra_sigmas[[pc]])))
    }
  }
  sigmas_list <- c(sigmas_list, list(list(label = "$\\sigma_{\\varepsilon}$", value = metrics$sigma_eps)))

  writeLines(.params_to_latex(params_df, model_name,
               equation = .build_equation_latex(params_df, mixed = TRUE, panel_cols = used_panel),
               sigmas   = sigmas_list, robust_df = robust_df),
             file.path(out_dir, paste0(model_name, "_params.tex")))
  writeLines(.stats_to_latex(metrics, model_name),
             file.path(out_dir, paste0(model_name, "_stats.tex")))
  if (make_plots) {
    tryCatch(.plot_marginal_means(fit, params_df, data, model_name, out_dir,
                                  is_mixed = TRUE, raw_data = df_est),
             error = function(e) message(sprintf("[%s] plots marginaux ignorés : %s",
                                                 model_name, conditionMessage(e))))
  }
  }   # fin du bloc de sauvegarde (save)

  invisible(list(fit = fit, params = params_df, metrics = metrics))
}

# ══════════════════════════════════════════════════════════════════════════════
# fit_mixed_nlme(df_est, rhs, panel_id_col, ...)
#   Ajuste un modèle à intercepts aléatoires avec nlme::lme (SANS structure AR).
#   Même modèle que run_mixed_linear_panel (lme4::lmer) mais sur le moteur nlme,
#   pour que M5 et M6 soient comparables sans effet de changement de paquet.
# ══════════════════════════════════════════════════════════════════════════════
fit_mixed_nlme <- function(df_est, rhs, panel_id_col = "rider_id",
                           method = "ML", target = SPEED_TARGET) {
  f  <- as.formula(paste(target, "~", rhs))
  vs <- unique(c(target, panel_id_col, all.vars(as.formula(paste("~", rhs)))))
  d  <- df_est[, vs[vs %in% names(df_est)], drop = FALSE]
  for (cn in names(d)) if (is.character(d[[cn]])) d[[cn]] <- factor(d[[cn]])
  before <- nrow(d); d <- d[complete.cases(d), ]
  if (before > nrow(d)) message(sprintf("[fit_mixed_nlme] ⚠ %d lignes supprimées (NaN)",
                                        before - nrow(d)))
  nlme::lme(f,
            random  = as.formula(paste("~ 1 |", paste(panel_id_col, collapse = "/"))),
            data    = d,
            method  = if (identical(toupper(method), "REML")) "REML" else "ML",
            control = nlme::lmeControl(opt = "nlminb", maxIter = 300,
                                       msMaxIter = 300, returnObject = TRUE))
}

# ══════════════════════════════════════════════════════════════════════════════
# print_robust_tp(fit, cluster_col, model_name)
#   Affiche UNIQUEMENT le t et la p-value cluster-robustes CR2 (+ étoiles).
#   S'appuie sur .robust_params_df (CR2 + dof de Satterthwaite) : aucune
#   estimation n'est refaite, seules les colonnes affichées sont restreintes.
#   Marche sur lme4::lmer comme sur nlme::lme.
# ══════════════════════════════════════════════════════════════════════════════
# ══════════════════════════════════════════════════════════════════════════════
# TEST DE WALD MULTI-DF CLUSTER-ROBUSTE (CR2 + HTZ)
# ══════════════════════════════════════════════════════════════════════════════
# Analogue ROBUSTE de la LRT pour decider si un TERME peut etre retire.
#
#   H0 : TOUS les coefficients du terme valent 0 simultanement (R beta = 0).
#   W  = (R b)' [R V R']^-1 (R b),  avec V = variance cluster-robuste CR2.
#
# Trois differences avec la LRT :
#   - elle ne compare pas deux vraisemblances, donc aucun reajustement n'est
#     necessaire et le N ne peut pas changer d'un modele a l'autre ;
#   - elle n'exige PAS que la structure de dependance soit bien specifiee,
#     contrairement a la LRT qui repose sur l'egalite de l'information ;
#   - test = "HTZ" (Tipton & Pustejovsky) approxime la loi par un F a df
#     denominateur estime : c'est le test recommande quand le nombre de
#     clusters est faible, ce qui est le cas ici (G ~ 18-19 riders).
#
# Un terme factoriel ou une interaction produit PLUSIEURS coefficients ; le
# retirer signifie les annuler tous a la fois, d'ou le test multi-df.

# Positions des coefficients engendres par `term` dans le vecteur des effets
# fixes, via l'attribut "assign" de la matrice de design.
.term_coef_idx <- function(fit, term) {
  mm  <- model.matrix(formula(fit), data = nlme::getData(fit))
  tl  <- attr(terms(formula(fit)), "term.labels")
  asg <- attr(mm, "assign")
  k   <- match(term, tl)
  if (is.na(k)) stop(sprintf("terme '%s' absent de la formule.\n  Termes : %s",
                             term, paste(tl, collapse = ", ")), call. = FALSE)
  idx <- which(asg == k)
  if (!length(idx)) stop(sprintf("terme '%s' n'engendre aucun coefficient.", term), call. = FALSE)
  idx
}

# Table des tests de Wald robustes, un par terme : le pendant d'une ANOVA de
# type III, mais avec la variance CR2. Le terme au p le plus eleve est le
# candidat au retrait.
wald_terms <- function(fit, cluster_col = "rider_id", test = "HTZ", terms = NULL) {
  if (!requireNamespace("clubSandwich", quietly = TRUE)) {
    warning("clubSandwich absent → test de Wald robuste indisponible"); return(NULL)
  }
  d  <- tryCatch(nlme::getData(fit), error = function(e) NULL)
  cl <- if (!is.null(d) && cluster_col %in% names(d)) d[[cluster_col]] else NULL
  if (is.null(cl)) { warning(sprintf("colonne cluster '%s' introuvable", cluster_col)); return(NULL) }
  tl <- attr(terms(formula(fit)), "term.labels")
  if (!is.null(terms)) tl <- intersect(terms, tl)
  rows <- lapply(tl, function(tm) {
    idx <- .term_coef_idx(fit, tm)
    w <- tryCatch(clubSandwich::Wald_test(
           fit, constraints = clubSandwich::constrain_zero(idx),
           vcov = "CR2", cluster = cl, test = test, tidy = TRUE),
         error = function(e) NULL)
    if (is.null(w)) return(NULL)
    data.frame(terme = tm, q = length(idx), Fstat = w$Fstat,
               df_num = w$df_num, df_denom = w$df_denom, p = w$p_val,
               stringsAsFactors = FALSE)
  })
  out <- do.call(rbind, Filter(Negate(is.null), rows))
  if (is.null(out)) return(NULL)
  out <- out[order(-out$p), ]           # candidat au retrait en tete
  attr(out, "n_clusters") <- length(unique(cl))
  attr(out, "test") <- test
  out
}

# Affichage + candidat au retrait.
print_wald_terms <- function(fit, cluster_col = "rider_id", model_name = NULL,
                             test = "HTZ", alpha = 0.05) {
  w <- wald_terms(fit, cluster_col, test)
  if (is.null(w)) return(invisible(NULL))
  cat(sprintf("%s— Wald multi-df cluster-robuste (CR2, %s ; cluster = %s, %d clusters)\n",
              if (is.null(model_name)) "" else paste0(model_name, " "),
              test, cluster_col, attr(w, "n_clusters")))
  cat("  H0 : tous les coefficients du terme sont nuls\n\n")
  sh <- data.frame(terme = w$terme, q = w$q,
                   F. = round(w$Fstat, 3), df_denom = round(w$df_denom, 2),
                   p = signif(w$p, 3),
                   ` ` = ifelse(w$p < .001, "***", ifelse(w$p < .01, "**",
                         ifelse(w$p < .05, "*", ifelse(w$p < .1, ".", "")))),
                   check.names = FALSE)
  print(sh, row.names = FALSE)
  drop <- w$terme[1]
  if (w$p[1] >= alpha)
    cat(sprintf("\n  → candidat au retrait : %s  (p = %.4f >= %.2f)\n", drop, w$p[1], alpha))
  else
    cat(sprintf("\n  → aucun terme retirable : le moins significatif est %s (p = %.4f)\n",
                drop, w$p[1]))
  invisible(w)
}

# Elimination descendante pilotee par le Wald robuste.
#
# A chaque tour : on ajuste le modele, on teste CHAQUE terme par un Wald
# multi-df CR2/HTZ, et on retire celui dont le p est le plus eleve tant qu'il
# depasse `alpha`. Contrairement a la chaine LRT :
#   - aucune comparaison de vraisemblances, donc rien n'exige que la structure
#     de dependance soit bien specifiee ;
#   - le N ne peut pas varier d'une etape a l'autre pour cause de NA, puisque
#     le jeu de variables ne fait que retrecir (on le fige au depart) ;
#   - l'ordre de retrait n'est plus choisi a la main : il sort des donnees.
#
# `keep` protege des termes qu'on veut conserver quoi qu'il arrive (ancrage
# theorique). Retour : list(rhs, fit, trace).
select_terms_wald <- function(df_est, rhs, model_name = "sel_wald",
                              panel_id_col = "rider_id", cor_id_col = NULL,
                              time_col = "second", ar_order = 0,
                              cluster_col = "rider_id", alpha = 0.05,
                              keep = character(0), method = "ML",
                              max_steps = 50, verbose = TRUE) {
  fe <- rhs; trace <- NULL; fit <- NULL
  # Lignes FIGEES au depart : cas complets sur TOUTES les variables du modele
  # initial. Sans cela, retirer un terme qui a des NA ferait grossir N en cours
  # de chaine, et les tests successifs ne porteraient plus sur les memes donnees.
  .vars <- unique(c(SPEED_TARGET, panel_id_col, cor_id_col, cluster_col,
                    if (ar_order >= 1) time_col,
                    all.vars(as.formula(paste("~", rhs)))))
  .vars <- intersect(.vars, names(df_est))
  .n0   <- nrow(df_est)
  df_est <- df_est[stats::complete.cases(as.data.frame(df_est)[, .vars, drop = FALSE]), , drop = FALSE]
  if (verbose && nrow(df_est) < .n0)
    cat(sprintf("  lignes figees : %d -> %d (cas complets sur le modele de depart)\n",
                .n0, nrow(df_est)))
  for (step in seq_len(max_steps)) {
    fit <- run_mixed_linear_panel_ar(
      df_est, rhs = fe, model_name = model_name,
      panel_id_col = panel_id_col, cor_id_col = cor_id_col, time_col = time_col,
      ar_order = ar_order, method = method,
      verbose = FALSE, make_plots = FALSE, save = FALSE)
    w <- wald_terms(fit$fit, cluster_col = cluster_col)
    if (is.null(w)) { warning("Wald indisponible — chaine interrompue"); break }
    cand <- w[!w$terme %in% keep, , drop = FALSE]
    if (!nrow(cand) || cand$p[1] < alpha) {
      if (verbose) {
        if (!nrow(cand)) cat("\n  → il ne reste que des termes proteges.\n")
        else cat(sprintf("\n  → arret : le moins significatif est %s (p = %.4f < %.2f)\n",
                         cand$terme[1], cand$p[1], alpha))
      }
      break
    }
    drop <- cand$terme[1]
    if (verbose)
      cat(sprintf("  etape %-2d  retrait de %-38s F(%d, %5.1f) = %7.3f  p = %.4f  [K=%d, N=%d]\n",
                  step, drop, cand$df_num[1], cand$df_denom[1], cand$Fstat[1], cand$p[1],
                  fit$metrics$K, fit$metrics$N))
    trace <- rbind(trace, data.frame(
      etape = step, terme_retire = drop, q = cand$q[1],
      F_HTZ = round(cand$Fstat[1], 3), df_denom = round(cand$df_denom[1], 2),
      p_Wald = signif(cand$p[1], 4), K_avant = fit$metrics$K, N = fit$metrics$N,
      stringsAsFactors = FALSE))
    fe <- drop_term(fe, drop)
    if (!nzchar(fe)) { fe <- "1"; break }
  }
  list(rhs = fe, fit = fit, trace = trace)
}

print_robust_tp <- function(fit, cluster_col = "rider_id", model_name = NULL,
                            digits = 3, show_df = FALSE) {
  pf <- .robust_params_df(fit, cluster_col)
  if (is.null(pf)) {
    message("[print_robust_tp] colonnes robustes indisponibles (clubSandwich ?)")
    return(invisible(NULL))
  }
  st <- function(p) ifelse(is.na(p), "", ifelse(p < .001, "***", ifelse(p < .01, "**",
                    ifelse(p < .05, "*", ifelse(p < .1, ".", "")))))
  out <- data.frame(Terme = rownames(pf), check.names = FALSE,
                    stringsAsFactors = FALSE)
  if (isTRUE(show_df)) out[["df"]] <- round(pf[["df"]], 2)
  out[["t robuste"]] <- round(pf[["t value"]], digits)
  out[["p robuste"]] <- signif(pf[["Pr(>|t|)"]], digits)
  out[[" "]]         <- st(pf[["Pr(>|t|)"]])
  cat(sprintf("%s— t et p cluster-robustes CR2 (cluster = %s, %s clusters)\n\n",
              if (is.null(model_name)) "" else paste0(model_name, " "),
              cluster_col, attr(pf, "n_clusters")))
  print(out, row.names = FALSE)
  invisible(out)
}

# ══════════════════════════════════════════════════════════════════════════════
# DIAGNOSTIC DES HYPOTHESES D'UN MODELE nlme::lme
#   Résidus normalisés (AR pris en compte) : vs ajustés, QQ, scale-location, ACF ;
#   QQ des effets aléatoires rider / trajet. Écrit un PDF par panneau et un CSV
#   de synthèse dans model_results_linear/<slug>/diagnostics/.
# ══════════════════════════════════════════════════════════════════════════════
diag_lme_assumptions <- function(fit, model_name, out_slug = NULL) {
  slug <- if (is.null(out_slug)) gsub("[^A-Za-z0-9]+", "_", model_name) else out_slug
  ddir <- file.path("model_results_linear", slug, "diagnostics")
  dir.create(ddir, recursive = TRUE, showWarnings = FALSE)
  rr  <- as.numeric(resid(fit, type = "normalized"))  # décorrélés (AR pris en compte)
  fitv<- as.numeric(fitted(fit))
  zc  <- function(x) (x - mean(x)) / sd(x)
  n   <- length(rr)
  pdf <- data.frame(fitted = fitv, resid = rr)

  # 1. Résidus vs ajustés
  p1 <- ggplot(pdf, aes(fitted, resid)) +
    geom_point(alpha = 0.15, size = 0.7, color = "#37474F") +
    geom_hline(yintercept = 0, color = "#E53935", linewidth = 0.8) +
    geom_smooth(method = "loess", se = FALSE, color = "#1565C0", linewidth = 0.8, linetype = "dashed") +
    labs(title = "Normalized residuals vs fitted", x = "Fitted (km/h)", y = "Normalized residual") +
    theme_bw(base_size = 11)

  # 2. QQ-plot résidus
  p2 <- ggplot(pdf, aes(sample = resid)) +
    stat_qq(alpha = 0.2, size = 0.7, color = "#37474F") + stat_qq_line(color = "#E53935", linewidth = 0.8) +
    labs(title = "Normal Q-Q of normalized residuals", x = "Theoretical quantiles", y = "Sample quantiles") +
    theme_bw(base_size = 11)

  # 3. Scale-location (homoscédasticité)
  p3 <- ggplot(pdf, aes(fitted, sqrt(abs(resid)))) +
    geom_point(alpha = 0.15, size = 0.7, color = "#37474F") +
    geom_smooth(method = "loess", se = FALSE, color = "#1565C0", linewidth = 0.8) +
    labs(title = "Scale-Location", x = "Fitted (km/h)", y = expression(sqrt(abs("residual")))) +
    theme_bw(base_size = 11)

  # 4. ACF des résidus normalisés
  ci   <- 1.96 / sqrt(n)
  ac   <- nlme::ACF(fit, resType = "normalized")
  acf1 <- ac$ACF[ac$lag == 1]; acf2 <- ac$ACF[ac$lag == 2]
  p4 <- ggplot(ac[ac$lag > 0, ], aes(lag, ACF)) +
    geom_hline(yintercept = c(-ci, ci), linetype = "dashed", color = "#E53935") +
    geom_hline(yintercept = 0, color = "grey40") +
    geom_segment(aes(xend = lag, yend = 0), color = "#1565C0", linewidth = 0.8) +
    geom_point(color = "#1565C0", size = 1.5) +
    labs(title = "ACF of normalized residuals", x = "Lag (steps)", y = "Autocorrelation") +
    theme_bw(base_size = 11)

  # 5-6. QQ-plots des effets aléatoires
  re_of <- function(nl) tryCatch(ranef(fit, level = nl)[, 1], error = function(e) NULL)
  re1 <- re_of(1)
  p5 <- ggplot(data.frame(re = zc(re1)), aes(sample = re)) +
    stat_qq(size = 1.2, color = "#37474F") + stat_qq_line(color = "#E53935") +
    labs(title = sprintf("Random-effects Q-Q — rider (n=%d)", length(re1)),
         x = "Theoretical quantiles", y = "Random effect") + theme_bw(base_size = 11)
  re2 <- re_of(2)
  p6 <- if (!is.null(re2) && length(re2) > 2) {
    ggplot(data.frame(re = zc(re2)), aes(sample = re)) +
      stat_qq(size = 1.2, color = "#37474F") + stat_qq_line(color = "#E53935") +
      labs(title = sprintf("Random-effects Q-Q — trip (n=%d)", length(re2)),
           x = "Theoretical quantiles", y = "Random effect") + theme_bw(base_size = 11)
  } else plot_spacer()

  fig <- (p1 | p2) / (p3 | p4) / (p5 | p6) +
    plot_annotation(title = sprintf("Assumption diagnostics — %s", model_name))
  print(fig)   # aperçu combiné en console
  # Sauvegarde de CHAQUE panneau en PNG séparé
  .panels <- list(resid_vs_fitted = p1, qq_resid = p2, scale_location = p3,
                  acf = p4, qq_ranef_rider = p5, qq_ranef_trip = p6)
  save_pdf <- function(path, p, w = 6, h = 4.5) {
    ok <- tryCatch({ ggsave(path, p, width = w, height = h, device = grDevices::cairo_pdf); TRUE },
                   error = function(e) FALSE)
    if (!ok) ggsave(path, p, width = w, height = h)   # repli : device pdf par défaut
  }
  for (.nm in names(.panels)) {
    pp <- .panels[[.nm]]
    if (inherits(pp, "ggplot"))
      save_pdf(file.path(ddir, sprintf("%s_%s.pdf", slug, .nm)), pp)
  }

  # ── Résumé numérique ────────────────────────────────────────────────────────
  sw <- if (n <= 5000) shapiro.test(rr) else shapiro.test(sample(rr, 5000))
  cat(sprintf("\n=== %s : hypothèses ===\n", model_name))
  cat(sprintf("  Résidus normalisés : moy=%.3f  sd=%.3f  (attendu 0 / 1)\n", mean(rr), sd(rr)))
  cat(sprintf("  Skewness=%.3f  Kurtosis excès=%.3f  |z|>3 : %.2f%% (attendu ~0.27%%)\n",
              mean(zc(rr)^3), mean(zc(rr)^4) - 3, 100 * mean(abs(zc(rr)) > 3)))
  cat(sprintf("  Shapiro-Wilk : W=%.4f  p=%.3g  (rejet fréquent si n grand — voir QQ-plot)\n",
              sw$statistic, sw$p.value))
  cat(sprintf("  ACF résiduelle : lag1=%.3f  lag2=%.3f  (bande ±%.3f) → %s\n", acf1, acf2, ci,
              if (abs(acf1) < ci) "lag1 dans la bande ✔" else "autocorrélation encore présente au lag1 ⚠"))
  diag_summary <- data.frame(
    model = model_name, n = n,
    resid_mean = round(mean(rr), 4), resid_sd = round(sd(rr), 4),
    skewness = round(mean(zc(rr)^3), 4),
    kurtosis_excess = round(mean(zc(rr)^4) - 3, 4),
    pct_abs_z_gt3 = round(100 * mean(abs(zc(rr)) > 3), 3),
    shapiro_W = round(as.numeric(sw$statistic), 4),
    shapiro_p = signif(sw$p.value, 4),
    acf_lag1 = round(acf1, 4), acf_lag2 = round(acf2, 4),
    ci_band = round(ci, 4), autocorr_lag1_ok = abs(acf1) < ci,
    stringsAsFactors = FALSE)
  write.csv(diag_summary, file.path(ddir, paste0(slug, "_diagnostics.csv")), row.names = FALSE)
  cat(sprintf("  ✔ figures + résumé → %s\n", ddir))
  invisible(NULL)
}

# ── Validation croisée par groupes de riders ─────────────────────────────────
# Chaque pli retire un paquet de `size` riders : on réajuste les modèles sur les
# autres et on prédit les riders retirés au niveau POPULATION (level = 0 : un
# rider inconnu n'a pas d'intercept aléatoire, et l'AR n'est pas utilisée pour
# prédire). C'est la question « que vaut le modèle pour un nouveau rider ? ».

# Paquets de `size` riders, aussi égaux que possible en nombre d'observations.
# Glouton : riders du plus gros au plus petit, chacun dans le paquet le moins
# chargé qui a encore de la place. K = ceiling(n_riders / size).
# Retour : vecteur nommé rider -> numéro de pli.
make_rider_folds <- function(df, size = 3, rider_col = "rider_id") {
  n_r  <- sort(table(as.character(df[[rider_col]])), decreasing = TRUE)
  K    <- ceiling(length(n_r) / size)
  load <- numeric(K); cnt <- integer(K)
  fold <- setNames(integer(length(n_r)), names(n_r))
  for (r in names(n_r)) {
    ok <- which(cnt < size)
    k  <- ok[which.min(load[ok])]
    fold[r] <- k; load[k] <- load[k] + n_r[[r]]; cnt[k] <- cnt[k] + 1L
  }
  fold
}

# Ajustement lme + AR(p) SANS les extras de run_mixed_linear_panel_ar (pas de
# réajustement ML, de modèle nul, de CR2, de figures) : même formule, mêmes
# contrôles, mêmes valeurs de départ, même repli si l'emboîté ne converge pas.
fit_lme_ar <- function(data, rhs, y = SPEED_TARGET, panel_cols = "rider_id",
                       cor_cols = NULL, time_col = "second", ar_order = 1,
                       method = "REML") {
  cor_cols <- if (is.null(cor_cols)) panel_cols else unique(c(panel_cols, cor_cols))
  cs <- if (ar_order < 1) NULL else nlme::corARMA(
    switch(as.character(ar_order), "1" = 0.8, "2" = c(0.5, 0.2), rep(0.2, ar_order)),
    form = as.formula(paste("~", time_col, "|", paste(cor_cols, collapse = "/"))),
    p = ar_order, q = 0)
  ctrl <- nlme::lmeControl(opt = "nlminb", maxIter = 300, msMaxIter = 300, returnObject = TRUE)
  f    <- as.formula(paste(y, "~", rhs))
  one  <- function(grp) nlme::lme(f, random = as.formula(paste("~ 1 |", grp)),
                                  correlation = cs, data = data, method = method, control = ctrl)
  if (length(panel_cols) == 1) return(one(panel_cols))
  tryCatch(one(paste(panel_cols, collapse = "/")),
           error = function(e) one(panel_cols[length(panel_cols)]))
}

# Termes estimables sur le train d'un pli : on retire (1) les colonnes
# constantes sur le train (ex. indicatrice portée seulement par les riders du
# test), (2) les facteurs dont le test a une modalité absente du train,
# (3) les termes colinéaires (pivot QR de la matrice du train).
.cv_terms <- function(terms, train, test) {
  isvar <- terms %in% names(train)
  ok <- vapply(seq_along(terms), function(i) {
    if (!isvar[i]) return(TRUE)                         # expression : on la garde
    x <- train[[terms[i]]]
    if (length(unique(x)) < 2) return(FALSE)
    !is.factor(x) || all(unique(as.character(test[[terms[i]]])) %in% levels(droplevels(x)))
  }, logical(1))
  keep <- terms[ok]
  if (length(keep)) {
    X <- model.matrix(as.formula(paste("~", paste(keep, collapse = " + "))), droplevels(train))
    q <- qr(X)
    if (q$rank < ncol(X)) {
      bad <- unique(attr(X, "assign")[q$pivot[-seq_len(q$rank)]])
      bad <- bad[bad > 0]                               # 0 = constante
      if (length(bad)) keep <- keep[-bad]
    }
  }
  list(keep = keep, dropped = setdiff(terms, keep))
}

.cv_metrics <- function(y, p, ref) {
  ok <- !is.na(p)
  e  <- p[ok] - y[ok]
  data.frame(N = sum(ok), MAE = mean(abs(e)), RMSE = sqrt(mean(e^2)), Biais = mean(e),
             R2_oos = 1 - sum(e^2) / sum((y[ok] - ref[ok])^2))
}

# specs : liste nommée de list(rhs, panel, cor, ar, method = "REML").
# Toutes les évaluations portent sur les MÊMES lignes : cas complets sur les
# variables de tous les modèles (+ persistance). Références incluses :
#   Moyenne_train    : moyenne de y sur le train (R2_oos = 0 par construction)
#   Moyenne_vehicule : moyenne de y par véhicule sur le train
#   Persistance      : y(t+1) prédit par la vitesse courante `persist_col`
# Retour : list(pred, folds, par_pli, global, par_vehicule, retires).
cv_lme_by_rider <- function(df, specs, size = 3, folds = NULL, y = SPEED_TARGET,
                            rider_col = "rider_id", time_col = "second",
                            veh_col = "vehicle", persist_col = "speed_t",
                            verbose = TRUE) {
  .terms <- function(rhs) setdiff(trimws(strsplit(rhs, "+", fixed = TRUE)[[1]]), c("", "1"))
  vars <- unique(c(y, rider_col, time_col, veh_col, persist_col,
                   unlist(lapply(specs, function(s) c(s$panel, s$cor, all.vars(as.formula(paste("~", s$rhs))))))))
  vars <- intersect(vars, names(df))
  d <- as.data.frame(df)[, vars, drop = FALSE]
  for (cn in names(d)) if (is.character(d[[cn]])) d[[cn]] <- factor(d[[cn]])
  n0 <- nrow(d)
  d  <- d[complete.cases(d), , drop = FALSE]

  if (is.null(folds)) folds <- make_rider_folds(d, size = size, rider_col = rider_col)
  d$.fold <- unname(folds[as.character(d[[rider_col]])])
  if (anyNA(d$.fold)) stop("riders sans pli : ",
                           paste(unique(d[[rider_col]][is.na(d$.fold)]), collapse = ", "))
  K <- max(d$.fold)
  grp_cols <- unique(c(rider_col, unlist(lapply(specs, function(s) c(s$panel, s$cor)))))
  if (verbose)
    cat(sprintf("CV par riders : %d lignes communes (sur %d), %d riders, %d plis de %d riders\n",
                nrow(d), n0, length(unique(d[[rider_col]])), K, size))

  pred <- list(); retires <- list()
  for (k in seq_len(K)) {
    tr <- droplevels(d[d$.fold != k, , drop = FALSE])
    te <- d[d$.fold == k, , drop = FALSE]
    # covariables facteurs du test sur les modalités du train (pas les
    # identifiants de groupes : les riders du test sont par définition inconnus)
    for (cn in setdiff(names(te), grp_cols)) if (is.factor(te[[cn]]))
      te[[cn]] <- factor(as.character(te[[cn]]), levels = levels(tr[[cn]]))
    out <- data.frame(fold = k, rider = as.character(te[[rider_col]]),
                      vehicle = if (veh_col %in% names(te)) as.character(te[[veh_col]]) else NA,
                      y = te[[y]], ref = mean(tr[[y]]), stringsAsFactors = FALSE)
    out$Moyenne_train <- out$ref
    if (veh_col %in% names(tr)) {
      mv <- tapply(tr[[y]], as.character(tr[[veh_col]]), mean)
      out$Moyenne_vehicule <- unname(mv[out$vehicle])
    }
    if (persist_col %in% names(te)) out$Persistance <- te[[persist_col]]

    for (m in names(specs)) {
      s  <- specs[[m]]
      tt <- .cv_terms(.terms(s$rhs), tr, te)
      if (length(tt$dropped))
        retires[[length(retires) + 1]] <- data.frame(fold = k, modele = m, terme = tt$dropped)
      rhs_k <- if (length(tt$keep)) paste(tt$keep, collapse = " + ") else "1"
      fit <- tryCatch(
        fit_lme_ar(tr, rhs_k, y = y, panel_cols = s$panel, cor_cols = s$cor,
                   time_col = time_col, ar_order = s$ar,
                   method = if (is.null(s$method)) "REML" else s$method),
        error = function(e) { message(sprintf("  pli %d, %s : échec (%s)", k, m, conditionMessage(e))); NULL })
      out[[m]] <- if (is.null(fit)) NA_real_ else
        as.numeric(predict(fit, newdata = te, level = 0))
    }
    pred[[k]] <- out
    if (verbose) cat(sprintf("  pli %2d : %d riders, %3d lignes test (%s)\n", k,
                             length(unique(out$rider)), nrow(out),
                             paste(unique(out$rider), collapse = ", ")))
  }
  pred <- do.call(rbind, pred)
  mods <- c(names(specs), intersect(c("Moyenne_train", "Moyenne_vehicule", "Persistance"), names(pred)))

  .tab <- function(dd, by = NULL) {
    grp <- if (is.null(by)) list(tout = dd) else split(dd, dd[[by]])
    do.call(rbind, lapply(names(grp), function(g) do.call(rbind, lapply(mods, function(m)
      cbind(groupe = g, modele = m, .cv_metrics(grp[[g]]$y, grp[[g]][[m]], grp[[g]]$ref))))))
  }
  par_pli <- .tab(pred, "fold"); names(par_pli)[1] <- "fold"
  global  <- .tab(pred)[, -1]
  # moyenne ± écart-type entre plis (variabilité d'un paquet de riders à l'autre)
  sd_pli  <- aggregate(cbind(MAE, RMSE, R2_oos) ~ modele, par_pli, sd)
  names(sd_pli)[-1] <- paste0("sd_pli_", names(sd_pli)[-1])
  global  <- merge(global, sd_pli, by = "modele", sort = FALSE)
  global  <- global[match(mods, global$modele), ]
  par_veh <- if (all(is.na(pred$vehicle))) NULL else .tab(pred, "vehicle")
  if (!is.null(par_veh)) names(par_veh)[1] <- "vehicule"
  retires <- if (length(retires)) do.call(rbind, retires) else NULL

  list(pred = pred, folds = folds, par_pli = par_pli, global = global,
       par_vehicule = par_veh, retires = retires)
}

cat("✔ Fonctions R chargées : run_linear, run_mixed_linear_panel, run_mixed_linear_panel_ar,\n  fit_mixed_nlme, print_robust_tp, diag_lme_assumptions, cv_lme_by_rider\n")
