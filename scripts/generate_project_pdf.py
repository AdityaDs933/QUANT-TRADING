"""
Professional Print-Ready PDF Project File Generator
Generates reports/Quantitative_Trading_Project_File.pdf using ReportLab.
Includes Cover Page, Certificate, Acknowledgement, TOC, 12 Detailed Chapters,
Mathematical Formulations, Styled Tables, Key Code Snippets, and 9 Embedded Figures.
"""

from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    Image,
    PageBreak,
    Paragraph,
    SimpleDocTemplate,
    Spacer,
    Table,
    TableStyle,
)

FIG_DIR = Path("reports/figures")
PDF_PATH = Path("reports/Quantitative_Trading_Project_File.pdf")

NAVY = colors.HexColor("#1B365D")
SLATE = colors.HexColor("#2C3E50")
LIGHT_BG = colors.HexColor("#F8FAFC")
CALLOUT_BG = colors.HexColor("#EFF6FF")
BORDER_GRAY = colors.HexColor("#CBD5E1")
CODE_BG = colors.HexColor("#F1F5F9")


def add_header_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    if doc.page > 1:
        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#64748B"))
        canvas.drawString(0.75 * inch, h - 0.5 * inch, "Applied Predictive Analysis — ML-Based Quantitative Trading System")
        canvas.drawRightString(w - 0.75 * inch, 0.45 * inch, f"Page {doc.page}")
        canvas.setStrokeColor(BORDER_GRAY)
        canvas.setLineWidth(0.5)
        canvas.line(0.75 * inch, h - 0.56 * inch, w - 0.75 * inch, h - 0.56 * inch)
        canvas.line(0.75 * inch, 0.58 * inch, w - 0.75 * inch, 0.58 * inch)
    canvas.restoreState()


def make_table(data, col_widths=None):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    style = TableStyle(
        [
            ("BACKGROUND", (0, 0), (-1, 0), NAVY),
            ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
            ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
            ("FONTSIZE", (0, 0), (-1, 0), 8.5),
            ("BOTTOMPADDING", (0, 0), (-1, 0), 6),
            ("TOPPADDING", (0, 0), (-1, 0), 6),
            ("FONTNAME", (0, 1), (-1, -1), "Helvetica"),
            ("FONTSIZE", (0, 1), (-1, -1), 8.2),
            ("TEXTCOLOR", (0, 1), (-1, -1), colors.HexColor("#1E293B")),
            ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
            ("GRID", (0, 0), (-1, -1), 0.4, BORDER_GRAY),
            ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
            ("LEFTPADDING", (0, 0), (-1, -1), 6),
            ("RIGHTPADDING", (0, 0), (-1, -1), 6),
            ("TOPPADDING", (0, 1), (-1, -1), 4),
            ("BOTTOMPADDING", (0, 1), (-1, -1), 4),
        ]
    )
    t.setStyle(style)
    return t


def add_fig(story, filename, caption, styles, max_w=6.3 * inch):
    p = FIG_DIR / filename
    if not p.exists():
        return
    with PILImage.open(p) as im:
        iw, ih = im.size
    aspect = ih / float(iw)
    w = max_w
    h = w * aspect
    if h > 3.6 * inch:
        h = 3.6 * inch
        w = h / aspect
    story.append(Spacer(1, 6))
    img = Image(str(p), width=w, height=h)
    img.hAlign = "CENTER"
    story.append(img)
    story.append(Paragraph(f"<i>{caption}</i>", styles["Caption"]))
    story.append(Spacer(1, 8))


def build_pdf():
    PDF_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc = SimpleDocTemplate(
        str(PDF_PATH),
        pagesize=A4,
        leftMargin=0.75 * inch,
        rightMargin=0.75 * inch,
        topMargin=0.75 * inch,
        bottomMargin=0.75 * inch,
        title="Machine Learning-Based Quantitative Trading System",
        author="Aditya Singh, Anhum, Tanveer",
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("CoverCourse", fontName="Helvetica-Bold", fontSize=11, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceAfter=18))
    styles.add(ParagraphStyle("CoverTitle", fontName="Helvetica-Bold", fontSize=24, leading=29, alignment=TA_CENTER, textColor=NAVY, spaceAfter=14))
    styles.add(ParagraphStyle("CoverSub", fontName="Helvetica-Oblique", fontSize=11, leading=16, alignment=TA_CENTER, textColor=SLATE, spaceAfter=28))
    styles.add(ParagraphStyle("H1", fontName="Helvetica-Bold", fontSize=14, leading=18, textColor=NAVY, spaceBefore=12, spaceAfter=6))
    styles.add(ParagraphStyle("H2", fontName="Helvetica-Bold", fontSize=11, leading=15, textColor=SLATE, spaceBefore=8, spaceAfter=4))
    styles.add(ParagraphStyle("Body", fontName="Helvetica", fontSize=9.8, leading=14, alignment=TA_JUSTIFY, spaceAfter=6))
    styles.add(ParagraphStyle("BulletItem", fontName="Helvetica", fontSize=9.5, leading=13.5, leftIndent=14, spaceAfter=4))
    styles.add(ParagraphStyle("Caption", fontName="Helvetica-Oblique", fontSize=8.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceBefore=3))
    styles.add(ParagraphStyle("CodeBox", fontName="Courier", fontSize=8.0, leading=11, backColor=CODE_BG, leftIndent=8, rightIndent=8, spaceBefore=4, spaceAfter=6))

    story = []

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    story.append(Spacer(1, 0.6 * inch))
    story.append(Paragraph("APPLIED PREDICTIVE ANALYSIS — PROJECT FILE", styles["CoverCourse"]))
    story.append(Spacer(1, 0.2 * inch))
    story.append(Paragraph("Machine Learning-Based<br/>Quantitative Trading System", styles["CoverTitle"]))
    story.append(
        Paragraph(
            "A Leak-Free, Regime-Aware, Friction-Modeled Research &amp; Execution Framework<br/>"
            "Combining Fractional Differentiation, Purged Walk-Forward Cross-Validation,<br/>"
            "XGBoost + SHAP Interpretability, and Causal Gaussian Hidden Markov Models",
            styles["CoverSub"],
        )
    )
    story.append(Spacer(1, 0.25 * inch))

    team_tbl = make_table(
        [
            ["Team Member", "Share", "Core Ownership"],
            ["Aditya Singh (Lead)", "70%", "Architecture, Stochastic Simulators, FracDiff, Alpha Factors, Purged CV, ML & SHAP, Causal HMM, Strategy, Backtester & Risk Engine"],
            ["Anhum", "15%", "Real Data Loader (yfinance + Parquet), Preprocessing, Technical Indicator Library, Plot Utilities & Documentation"],
            ["Tanveer", "15%", "Data Continuity Inspector, Statistical EDA, Model Evaluator, Tear Sheets, Presentation & 33-Test Pytest Suite"],
        ],
        col_widths=[1.6 * inch, 0.65 * inch, 4.45 * inch],
    )
    story.append(team_tbl)
    story.append(Spacer(1, 0.5 * inch))
    story.append(
        Paragraph(
            "<b>GitHub Repository:</b> https://github.com/AdityaDs933/QUANT-TRADING<br/>"
            "<b>Tech Stack:</b> Python 3.14 | XGBoost | SHAP | Scikit-Learn | Statsmodels | Pytest<br/>"
            "<b>Academic Year:</b> 2026",
            ParagraphStyle("Meta", fontName="Helvetica", fontSize=9.5, leading=15, alignment=TA_CENTER, textColor=colors.HexColor("#475569")),
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # CERTIFICATE & ACKNOWLEDGEMENT
    # =========================================================================
    story.append(Paragraph("Certificate &amp; Declaration", styles["H1"]))
    story.append(
        Paragraph(
            "This is to certify that the project file titled <b>\"Machine Learning-Based Quantitative Trading System\"</b> "
            "submitted in partial fulfillment of the coursework for <b>Applied Predictive Analysis</b> is an authentic "
            "record of original research, software engineering, and empirical backtesting carried out by "
            "<b>Aditya Singh (70%)</b>, <b>Anhum (15%)</b>, and <b>Tanveer (15%)</b>.",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "All empirical equity datasets (AAPL, MSFT, NVDA, SPY, QQQ from 2018–2024) and synthetic stochastic simulations "
            "(Geometric Brownian Motion and Merton Jump-Diffusion) were processed through strictly causal, leakage-free "
            "pipelines verified by 33 automated unit tests.",
            styles["Body"],
        )
    )
    story.append(Spacer(1, 0.35 * inch))
    story.append(
        make_table(
            [
                ["Submitted By", "Signature", "Evaluated By", "Remarks"],
                ["Aditya Singh (Lead)", "_______________", "Course Mentor / Examiner", "_______________"],
                ["Anhum", "_______________", "Date of Submission", "December 2026"],
                ["Tanveer", "_______________", "Test Suite Status", "33 / 33 Passed"],
            ],
            col_widths=[1.7 * inch, 1.5 * inch, 1.8 * inch, 1.7 * inch],
        )
    )
    story.append(Spacer(1, 0.4 * inch))
    story.append(Paragraph("Acknowledgement", styles["H1"]))
    story.append(
        Paragraph(
            "We express our sincere gratitude to our Applied Predictive Analysis professor for guiding us to build a "
            "rigorous, industry-oriented quantitative system rather than a naive academic toy. We also thank the open-source "
            "scientific Python community (NumPy, Pandas, Scikit-Learn, Statsmodels, XGBoost, and SHAP) whose tools powered "
            "our research.",
            styles["Body"],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    story.append(Paragraph("Table of Contents", styles["H1"]))
    story.append(
        make_table(
            [
                ["Chapter", "Topic Covered"],
                ["Chapter 1", "Executive Summary & Financial Machine Learning Pitfalls"],
                ["Chapter 2", "System Architecture & Modular Software Engineering"],
                ["Chapter 3", "Dataset Architecture: Real-World & Synthetic Stochastic Markets"],
                ["Chapter 4", "Preprocessing, Stationarity Audit (ADF/KPSS) & Fractional Differentiation"],
                ["Chapter 5", "Exploratory Data Analysis & Stylized Empirical Facts"],
                ["Chapter 6", "Quantitative Feature Engineering (31 Factors) & Triple-Barrier Labeling"],
                ["Chapter 7", "Data Leakage Prevention & Purged Walk-Forward Cross-Validation"],
                ["Chapter 8", "Machine Learning Models, Comparison & SHAP Interpretability"],
                ["Chapter 9", "Unsupervised Market Regime Detection (Causal Gaussian HMM)"],
                ["Chapter 10", "Trading Strategy, Volatility Targeting & Friction-Aware Backtesting"],
                ["Chapter 11", "Multi-Asset Empirical Results & Synthetic Black-Swan Stress Testing"],
                ["Chapter 12", "Software Verification, Limitations, Future Work & Viva Q&A"],
            ],
            col_widths=[1.3 * inch, 5.4 * inch],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 1 & 2
    # =========================================================================
    story.append(Paragraph("Chapter 1: Executive Summary &amp; Financial ML Pitfalls", styles["H1"]))
    story.append(
        Paragraph(
            "Financial time series violate classical i.i.d. machine learning assumptions due to non-stationarity, "
            "low signal-to-noise ratios, heavy-tailed (leptokurtic) return distributions, and abrupt regime shifts. "
            "Our system resolves these challenges end-to-end:",
            styles["Body"],
        )
    )
    story.append(
        make_table(
            [
                ["Pitfall", "Failure Mechanism", "System Safeguard"],
                ["Non-Stationarity (I(1))", "Raw prices drift into unseen ranges, breaking tree splits.", "Fractional Differentiation (d*=0.35) + normalized ratios."],
                ["Lookahead Bias", "Scalers or HMM smoothing leak future t+k into time t.", "Causal ffill, in-fold scaler, forward HMM alpha_t, t+1 lag."],
                ["Label Overlap Leakage", "K-Fold CV shuffles time and leaks 5-day forward labels.", "PurgedWalkForwardCV with 10-day purge+embargo gap."],
                ["Zero-Friction Illusion", "Ignoring fees makes noisy high-turnover trades look profitable.", "10 bps commission + 5 bps slippage + probability deadband."],
            ],
            col_widths=[1.6 * inch, 2.5 * inch, 2.6 * inch],
        )
    )
    story.append(Spacer(1, 8))
    story.append(Paragraph("Chapter 2: System Architecture &amp; Modular Software Design", styles["H1"]))
    story.append(
        Paragraph(
            "Enforced by Abstract Base Classes (BaseDataLoader, BaseQuantModel, BaseStrategy) in src/utils/base_interfaces.py "
            "and centralized YAML configuration in config/config.yaml, the pipeline executes in seven unidirectional stages:",
            styles["Body"],
        )
    )
    story.append(
        Paragraph(
            "1. Ingestion (yfinance + GBM/Merton) -> 2. Preprocessing &amp; Stationarity -> 3. Alpha Factors (31) &amp; Triple-Barrier -> "
            "4. Purged Walk-Forward CV &amp; VIF Pruning -> 5. ML Models (Logistic, ElasticNet, RF, XGBoost) &amp; SHAP -> "
            "6. Causal HMM Regimes &amp; Vol-Targeted Sizing -> 7. Friction Backtester (15 bps, t+1 lag) &amp; Stress Tests.",
            styles["CodeBox"],
        )
    )

    # =========================================================================
    # CHAPTER 3 & 4
    # =========================================================================
    story.append(Paragraph("Chapter 3: Dataset Architecture (Real-World &amp; Synthetic)", styles["H1"]))
    story.append(
        Paragraph(
            "Real-world daily OHLCV bars (2018-01-02 to 2024-12-30; 1,760 raw bars, 1,825 business-day bars) were cached in "
            "Parquet for AAPL, MSFT, NVDA, SPY, and QQQ using split/dividend-adjusted Adj Close. Alongside real data, we simulated "
            "1,513 bars each of Geometric Brownian Motion (SYN_GBM: Gaussian baseline) and Merton Jump-Diffusion (SYN_MERTON: "
            "Poisson jumps modeling black-swan crashes).",
            styles["Body"],
        )
    )
    add_fig(story, "normalized_prices.png", "Figure 3.1: Base-100 Normalized Price Trajectories across Real Equities and Benchmarks (2018–2024).", styles)

    story.append(Paragraph("Chapter 4: Stationarity Audit &amp; Fractional Differentiation", styles["H1"]))
    story.append(
        Paragraph(
            "Raw prices are I(1) unit roots, while integer returns (d=1) erase 96% of price memory. Applying Marcos Lopez de Prado's "
            "Fractional Differentiation (1 - B)^d, AAPL achieves ADF stationarity at d* = 0.35 (stat = -3.0096, p = 0.0340) while "
            "retaining 84.4% correlation with historical price memory (vs. 4.0% at d=1.0).",
            styles["Body"],
        )
    )
    story.append(
        make_table(
            [
                ["Series", "ADF Stat", "ADF p-val", "KPSS Stat", "KPSS p-val", "Econometric Diagnosis"],
                ["AAPL (Raw Price)", "+0.1770", "0.9709", "6.2342", "0.0100", "Non-Stationary / Unit Root (I(1))"],
                ["AAPL (Log Returns)", "-13.4185", "4.24e-25", "0.0678", "0.1000", "Strictly Stationary (I(0))"],
                ["SPY (Raw Price)", "+0.2775", "0.9763", "5.7717", "0.0100", "Non-Stationary / Unit Root (I(1))"],
                ["SPY (Log Returns)", "-12.2596", "9.14e-23", "0.0468", "0.1000", "Strictly Stationary (I(0))"],
                ["SYN_MERTON (Returns)", "-20.9388", "0.0000", "0.0958", "0.1000", "Strictly Stationary (I(0))"],
            ],
            col_widths=[1.5 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 0.85 * inch, 1.8 * inch],
        )
    )
    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 5
    # =========================================================================
    story.append(Paragraph("Chapter 5: Exploratory Data Analysis &amp; Stylized Facts", styles["H1"]))
    story.append(
        make_table(
            [
                ["Asset", "Ann. Ret", "Ann. Vol", "Skewness", "Kurtosis", "ARCH LM (p-val)", "Max DD (Duration)"],
                ["AAPL", "28.61%", "29.99%", "-0.2205", "8.54", "309.4 (1.6e-60)", "-38.52% (368d)"],
                ["MSFT", "26.10%", "28.38%", "-0.2615", "10.52", "530.6 (1.3e-107)", "-37.15% (408d)"],
                ["NVDA", "56.90%", "50.15%", "-0.2494", "6.76", "136.2 (2.5e-24)", "-66.34% (387d)"],
                ["SPY", "13.27%", "19.18%", "-0.8104", "16.09", "695.3 (6.4e-143)", "—"],
                ["QQQ", "18.49%", "23.76%", "-0.5436", "9.31", "490.3 (5.1e-99)", "—"],
            ],
            col_widths=[0.7 * inch, 0.8 * inch, 0.8 * inch, 0.85 * inch, 0.75 * inch, 1.35 * inch, 1.45 * inch],
        )
    )
    add_fig(story, "return_distributions.png", "Figure 5.1: Empirical Return Distributions vs. Gaussian Fit (Leptokurtic Fat Tails).", styles)
    add_fig(story, "aapl_vol_clustering.png", "Figure 5.2: AAPL Daily Returns & 21-Day Rolling Volatility (ARCH Clustering).", styles)
    add_fig(story, "correlation_heatmap.png", "Figure 5.3: Cross-Asset Correlation Matrix (Average Pairwise Correlation = 0.776).", styles)
    add_fig(story, "underwater_drawdown.png", "Figure 5.4: Underwater Peak-to-Trough Drawdown Curves Across Universe.", styles)
    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 6 & 7
    # =========================================================================
    story.append(Paragraph("Chapter 6: Feature Engineering &amp; Triple-Barrier Labeling", styles["H1"]))
    story.append(
        Paragraph(
            "AlphaFactorEngine computes 31 scale-invariant features (28 for synthetic assets) and 3 targets across 1,621 valid rows:",
            styles["Body"],
        )
    )
    story.append(
        make_table(
            [
                ["Factor Family", "Count", "Engineered Attributes"],
                ["Returns & Lags", "7", "ret_1d, ret_5d, ret_10d, ret_21d, ret_63d, ret_lag1, ret_lag2"],
                ["Normalized Trend", "6", "price_ema20_ratio, price_ema50_ratio, price_ema200_ratio, ema10_ema50_spread, macd_norm, macd_hist_norm"],
                ["Mean Reversion", "4", "rsi_14, bb_pct_b, bb_width, price_zscore_20"],
                ["Range Volatility", "6", "vol_10d, vol_21d, vol_ratio_10_63, parkinson_vol_21d, garman_klass_vol_21d, atr_norm_14"],
                ["Volume & Flow", "4", "volume_zscore_20, obv_zscore_20, vwap_20_dev, cmf_20"],
                ["FracDiff & Cross-Asset", "4", "frac_diff_d35 (d=0.35), excess_ret_5d, excess_ret_21d, rolling_beta_63"],
                ["Targets", "3", "target_fwd_ret_5d, target_dir_5d, target_tb_5d (Triple-Barrier)"],
            ],
            col_widths=[1.5 * inch, 0.65 * inch, 4.55 * inch],
        )
    )
    story.append(Spacer(1, 6))
    story.append(Paragraph("Chapter 7: Leakage Prevention &amp; Purged Walk-Forward CV", styles["H1"]))
    story.append(Paragraph("• <b>Zero-Lookahead Perturbation Test:</b> Future prices (t > 250) multiplied by 5x–10x leave features at t <= 250 bit-for-bit identical.", styles["BulletItem"]))
    story.append(Paragraph("• <b>PurgedWalkForwardCV:</b> 5 chronological expanding folds with a 10-day gap (purge_window=5 + embargo_window=5).", styles["BulletItem"]))
    story.append(Paragraph("• <b>In-Fold FeatureSelector:</b> Prunes collinearity (VIF <= 10 via diag(R^-1)), ranks by Spearman Rank IC, caps at 18 features, and fits StandardScaler strictly on each training fold.", styles["BulletItem"]))

    # =========================================================================
    # CHAPTER 8 & 9
    # =========================================================================
    story.append(Paragraph("Chapter 8: Machine Learning Models &amp; SHAP Interpretability", styles["H1"]))
    story.append(
        make_table(
            [
                ["Model (AAPL, N=1,351 OOS)", "OOS Accuracy", "F1 Score", "OOS ROC-AUC", "OOS Log-Loss", "OOS Rank IC"],
                ["Logistic_L2 (C=0.1)", "0.5211", "0.5752", "0.4914", "0.7754", "-0.0528"],
                ["ElasticNet (alpha=0.05)", "0.5278", "0.6585", "0.4849", "0.8580", "-0.0755"],
                ["RandomForest (max_depth=5)", "0.5174", "0.5642", "0.5021", "0.7117", "-0.0444"],
                ["XGBoost (Regularized)", "0.5248", "0.5479", "0.5694", "0.6837", "+0.0697"],
            ],
            col_widths=[2.0 * inch, 0.95 * inch, 0.85 * inch, 0.95 * inch, 1.0 * inch, 0.95 * inch],
        )
    )
    add_fig(story, "tearsheet_model_comparison.png", "Figure 8.1: Out-of-Sample Model Comparison under 5-Fold Purged Walk-Forward CV (AAPL).", styles)
    add_fig(story, "shap_importance.png", "Figure 8.2: Global SHAP Feature Importance for Regularized XGBoost (Top Driver: vol_21d = 0.1579).", styles)

    story.append(Paragraph("Chapter 9: Unsupervised Market Regime Detection (Causal HMM)", styles["H1"]))
    story.append(
        Paragraph(
            "A custom pure-NumPy 3-state Multivariate Gaussian HMM (Baum-Welch EM) detects latent regimes using causal "
            "forward-only filtering alpha_t = P(S_t | O_{1:t}). States are sorted by volatility: Calm (966d), Normal (587d), Crisis (68d on AAPL).",
            styles["Body"],
        )
    )
    add_fig(story, "tearsheet_hmm_regimes.png", "Figure 9.1: Causal Gaussian HMM Regime Classification Overlaid on AAPL Price.", styles)
    story.append(PageBreak())

    # =========================================================================
    # CHAPTER 10 & 11
    # =========================================================================
    story.append(Paragraph("Chapter 10: Strategy, Dynamic Sizing &amp; Realistic Backtesting", styles["H1"]))
    story.append(Paragraph("• <b>Deadband &amp; Regime Gating:</b> Enters Long (+1) when XGBoost prob_up >= 0.51; scales exposure to 35% during HMM Crisis Regime 2.", styles["BulletItem"]))
    story.append(Paragraph("• <b>Volatility Targeting:</b> w_t = min(1.0, 0.22 / realized_vol_t) stabilizes portfolio volatility.", styles["BulletItem"]))
    story.append(Paragraph("• <b>Microstructure Friction:</b> Strict t+1 execution lag with 10 bps commission + 5 bps slippage (15 bps total) per turnover.", styles["BulletItem"]))

    story.append(Paragraph("Chapter 11: Multi-Asset Empirical Results &amp; Stress Testing", styles["H1"]))
    story.append(
        make_table(
            [
                ["Asset", "XGB AUC", "Rank IC", "Cum. Ret", "Strat Vol (B&H)", "Strat MDD (B&H)", "CVaR 95% (B&H)", "Profit Factor"],
                ["AAPL", "0.5694", "+0.0697", "+109.06%", "13.75% (30.72%)", "-19.05% (-31.43%)", "-2.01% (-4.33%)", "1.3241"],
                ["MSFT", "0.5591", "+0.1182", "+84.09%", "13.58% (29.48%)", "-21.14% (-37.15%)", "-2.10% (-4.19%)", "1.2711"],
                ["NVDA", "0.5216", "+0.0342", "+28.23%", "11.87% (51.61%)", "-16.74% (-66.34%)", "-1.78% (-6.79%)", "1.1935"],
            ],
            col_widths=[0.6 * inch, 0.65 * inch, 0.7 * inch, 0.75 * inch, 1.05 * inch, 1.15 * inch, 1.05 * inch, 0.75 * inch],
        )
    )
    add_fig(story, "tearsheet_equity_and_drawdown.png", "Figure 11.1: AAPL Out-of-Sample Equity Curve, Underwater Drawdown & Position Weights.", styles)
    add_fig(story, "tearsheet_monthly_heatmap.png", "Figure 11.2: AAPL ML Strategy Monthly Net Returns Heatmap (%).", styles)

    story.append(Paragraph("Synthetic Black-Swan Stress Test (Frozen AAPL Pipeline)", styles["H2"]))
    story.append(
        make_table(
            [
                ["Synthetic Scenario", "Strategy CAGR", "Benchmark CAGR", "Strategy Max DD", "Benchmark Max DD", "Strategy CVaR 95%"],
                ["SYN_MERTON (Jump Crash)", "-4.61%", "-6.27%", "-40.78%", "-44.29%", "-2.10%"],
                ["SYN_GBM (Random Walk)", "-2.00%", "+0.30%", "-40.16%", "-34.55%", "-2.31%"],
            ],
            col_widths=[1.7 * inch, 0.95 * inch, 1.05 * inch, 1.0 * inch, 1.05 * inch, 0.95 * inch],
        )
    )

    # =========================================================================
    # CHAPTER 12
    # =========================================================================
    story.append(Paragraph("Chapter 12: Verification, Limitations, Future Work &amp; References", styles["H1"]))
    story.append(
        Paragraph(
            "All 33 automated unit tests across 6 pytest modules pass in 5.96 seconds. Key limitations include daily bar "
            "resolution, long-only allocation constraints, and high universe correlation (0.776). Future extensions include "
            "multi-asset cross-sectional long-short portfolios (equities, bonds, commodities, FX) and secondary meta-labeling.",
            styles["Body"],
        )
    )
    story.append(Paragraph("References", styles["H2"]))
    story.append(Paragraph("1. Lopez de Prado, M. (2018). <i>Advances in Financial Machine Learning</i>. Wiley.", styles["BulletItem"]))
    story.append(Paragraph("2. Merton, R. C. (1976). Option pricing when underlying stock returns are discontinuous. <i>JFE</i>, 3(1–2).", styles["BulletItem"]))
    story.append(Paragraph("3. Parkinson, M. (1980) &amp; Garman, M., Klass, M. (1980). Range-based volatility estimators. <i>Journal of Business</i>.", styles["BulletItem"]))
    story.append(Paragraph("4. Lundberg, S., &amp; Lee, S. (2017). A unified approach to interpreting model predictions (SHAP). <i>NeurIPS</i>.", styles["BulletItem"]))
    story.append(Paragraph("5. Engle, R. F. (1982). Autoregressive conditional heteroskedasticity (ARCH). <i>Econometrica</i>, 50(4).", styles["BulletItem"]))

    doc.build(story, onFirstPage=add_header_footer, onLaterPages=add_header_footer)
    print(f"[SUCCESS] PDF Project File generated at: {PDF_PATH.resolve()}")


if __name__ == "__main__":
    build_pdf()
