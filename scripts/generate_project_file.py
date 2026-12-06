"""
Professional Academic Project File (.docx) Generator
Generates reports/Quantitative_Trading_Project_File.docx with:
- Cover Page, Certificate/Declaration, Table of Contents
- 12 Structured Technical Chapters
- Styled Tables, Callout Boxes, and Embedded High-Resolution Figures
"""

from pathlib import Path
from docx import Document
from docx.shared import Inches, Pt, RGBColor
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.enum.table import WD_TABLE_ALIGNMENT, WD_ALIGN_VERTICAL
from docx.oxml import OxmlElement, parse_xml
from docx.oxml.ns import nsdecls, qn

FIG_DIR = Path("reports/figures")
OUT_PATH = Path("reports/Quantitative_Trading_Project_File.docx")

NAVY = RGBColor(0x1B, 0x36, 0x5D)
SLATE = RGBColor(0x2C, 0x3E, 0x50)
MUTED = RGBColor(0x55, 0x55, 0x55)


def set_cell_shading(cell, fill_hex: str) -> None:
    shading = parse_xml(f'<w:shd {nsdecls("w")} w:fill="{fill_hex}"/>')
    cell._tc.get_or_add_tcPr().append(shading)


def set_table_borders(table) -> None:
    tblPr = table._tbl.tblPr
    borders = parse_xml(
        f'<w:tblBorders {nsdecls("w")}>'
        '<w:top w:val="single" w:sz="6" w:space="0" w:color="CBD5E1"/>'
        '<w:bottom w:val="single" w:sz="8" w:space="0" w:color="1B365D"/>'
        '<w:insideH w:val="single" w:sz="4" w:space="0" w:color="E2E8F0"/>'
        '<w:left w:val="none"/><w:right w:val="none"/><w:insideV w:val="none"/>'
        "</w:tblBorders>"
    )
    tblPr.append(borders)


def add_styled_table(doc: Document, headers: list, rows: list) -> None:
    table = doc.add_table(rows=1 + len(rows), cols=len(headers))
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    set_table_borders(table)

    # Header row
    hdr_cells = table.rows[0].cells
    for i, text in enumerate(headers):
        hdr_cells[i].text = ""
        p = hdr_cells[i].paragraphs[0]
        p.paragraph_format.space_before = Pt(4)
        p.paragraph_format.space_after = Pt(4)
        run = p.add_run(text)
        run.bold = True
        run.font.size = Pt(9.5)
        run.font.color.rgb = RGBColor(0xFF, 0xFF, 0xFF)
        set_cell_shading(hdr_cells[i], "1B365D")
        hdr_cells[i].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    # Body rows
    for r_idx, row_data in enumerate(rows):
        row_cells = table.rows[r_idx + 1].cells
        bg = "F8FAFC" if r_idx % 2 == 1 else "FFFFFF"
        for c_idx, val in enumerate(row_data):
            row_cells[c_idx].text = ""
            p = row_cells[c_idx].paragraphs[0]
            p.paragraph_format.space_before = Pt(3)
            p.paragraph_format.space_after = Pt(3)
            run = p.add_run(str(val))
            run.font.size = Pt(9.0)
            run.font.color.rgb = RGBColor(0x1E, 0x29, 0x3B)
            set_cell_shading(row_cells[c_idx], bg)
            row_cells[c_idx].vertical_alignment = WD_ALIGN_VERTICAL.CENTER

    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def add_heading_1(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(14)
    p.paragraph_format.space_after = Pt(6)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(15)
    run.font.color.rgb = NAVY
    # Bottom border under H1
    pBdr = parse_xml(
        f'<w:pBdr {nsdecls("w")}><w:bottom w:val="single" w:sz="8" w:space="4" w:color="1B365D"/></w:pBdr>'
    )
    p._p.get_or_add_pPr().append(pBdr)


def add_heading_2(doc: Document, text: str) -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_before = Pt(10)
    p.paragraph_format.space_after = Pt(4)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    run.bold = True
    run.font.size = Pt(12)
    run.font.color.rgb = SLATE


def add_body(doc: Document, text: str, bold_prefix: str = "") -> None:
    p = doc.add_paragraph()
    p.paragraph_format.space_after = Pt(5)
    p.paragraph_format.line_spacing = 1.15
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.size = Pt(10.5)
    r = p.add_run(text)
    r.font.size = Pt(10.5)


def add_bullet(doc: Document, bold_prefix: str, text: str) -> None:
    p = doc.add_paragraph(style="List Bullet")
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.line_spacing = 1.12
    if bold_prefix:
        r_pre = p.add_run(bold_prefix)
        r_pre.bold = True
        r_pre.font.size = Pt(10.0)
    r = p.add_run(text)
    r.font.size = Pt(10.0)


def add_callout(doc: Document, title: str, text: str) -> None:
    tbl = doc.add_table(rows=1, cols=1)
    tbl.alignment = WD_TABLE_ALIGNMENT.CENTER
    cell = tbl.cell(0, 0)
    set_cell_shading(cell, "EFF6FF")
    tcPr = cell._tc.get_or_add_tcPr()
    borders = parse_xml(
        f'<w:tcBorders {nsdecls("w")}>'
        '<w:left w:val="single" w:sz="18" w:space="0" w:color="1B365D"/>'
        '<w:top w:val="none"/><w:right w:val="none"/><w:bottom w:val="none"/>'
        "</w:tcBorders>"
    )
    tcPr.append(borders)
    p = cell.paragraphs[0]
    p.paragraph_format.space_before = Pt(4)
    p.paragraph_format.space_after = Pt(4)
    r1 = p.add_run(f"{title}: ")
    r1.bold = True
    r1.font.size = Pt(10.0)
    r1.font.color.rgb = NAVY
    r2 = p.add_run(text)
    r2.font.size = Pt(10.0)
    doc.add_paragraph().paragraph_format.space_after = Pt(3)


def add_figure(doc: Document, filename: str, caption: str, width: float = 5.8) -> None:
    img_path = FIG_DIR / filename
    if not img_path.exists():
        return
    p_img = doc.add_paragraph()
    p_img.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_img.paragraph_format.space_before = Pt(6)
    p_img.paragraph_format.space_after = Pt(2)
    p_img.paragraph_format.keep_with_next = True
    p_img.add_run().add_picture(str(img_path), width=Inches(width))

    p_cap = doc.add_paragraph()
    p_cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_cap.paragraph_format.space_after = Pt(8)
    rc = p_cap.add_run(caption)
    rc.italic = True
    rc.font.size = Pt(9.0)
    rc.font.color.rgb = MUTED


def add_page_number_footer(section) -> None:
    footer = section.footer
    p = footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    r1 = p.add_run("Quantitative Trading System Using Machine Learning  |  Page ")
    r1.font.size = Pt(8.5)
    r1.font.color.rgb = MUTED
    fldChar1 = parse_xml(r'<w:fldChar %s w:fldCharType="begin"/>' % nsdecls("w"))
    instrText = parse_xml(r'<w:instrText %s xml:space="preserve"> PAGE </w:instrText>' % nsdecls("w"))
    fldChar2 = parse_xml(r'<w:fldChar %s w:fldCharType="end"/>' % nsdecls("w"))
    r_pg = p.add_run()
    r_pg.font.size = Pt(8.5)
    r_pg.font.color.rgb = MUTED
    r_pg._r.append(fldChar1)
    r_pg._r.append(instrText)
    r_pg._r.append(fldChar2)


def build_project_file() -> None:
    doc = Document()

    # Global style
    normal_style = doc.styles["Normal"]
    normal_style.font.name = "Calibri"
    normal_style.font.size = Pt(10.5)

    for section in doc.sections:
        section.top_margin = Inches(0.85)
        section.bottom_margin = Inches(0.85)
        section.left_margin = Inches(0.90)
        section.right_margin = Inches(0.90)
        add_page_number_footer(section)

    # =========================================================================
    # COVER PAGE
    # =========================================================================
    p_course = doc.add_paragraph()
    p_course.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_course.paragraph_format.space_before = Pt(36)
    r_c = p_course.add_run("APPLIED PREDICTIVE ANALYSIS — CAPSTONE PROJECT FILE")
    r_c.bold = True
    r_c.font.size = Pt(12)
    r_c.font.color.rgb = MUTED

    p_title = doc.add_paragraph()
    p_title.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_title.paragraph_format.space_before = Pt(36)
    p_title.paragraph_format.space_after = Pt(10)
    r_t = p_title.add_run("Machine Learning-Based\nQuantitative Trading System")
    r_t.bold = True
    r_t.font.size = Pt(26)
    r_t.font.color.rgb = NAVY

    p_sub = doc.add_paragraph()
    p_sub.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_sub.paragraph_format.space_after = Pt(36)
    r_s = p_sub.add_run(
        "A Leak-Free, Regime-Aware, Friction-Modeled Research & Execution Framework\n"
        "Combining Fractional Differentiation, Purged Walk-Forward Validation,\n"
        "XGBoost + SHAP Interpretability, and Causal Hidden Markov Models"
    )
    r_s.italic = True
    r_s.font.size = Pt(11.5)
    r_s.font.color.rgb = SLATE

    add_styled_table(
        doc,
        ["Team Member", "Workload Share", "Primary Technical Ownership"],
        [
            ["Aditya Singh (Team Lead)", "70%", "System Architecture, Stochastic Generators, Stationarity & FracDiff, Alpha Factors, Purged CV, ML Models & SHAP, Causal HMM, Strategy, Backtester & Risk Engine"],
            ["Anhum", "15%", "Real Market Data Loader (yfinance + Parquet), Preprocessing Pipeline, Technical Indicator Library, Visualization Helpers & Documentation"],
            ["Tanveer", "15%", "Data Continuity Inspector, Statistical EDA, Model Evaluator, Tear Sheet Visuals, Presentation Deck & 33-Test Pytest Suite"],
        ],
    )

    p_meta = doc.add_paragraph()
    p_meta.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p_meta.paragraph_format.space_before = Pt(28)
    r_m = p_meta.add_run(
        "GitHub Repository: https://github.com/AdityaDs933/QUANT-TRADING\n"
        "Technology Stack: Python 3.14  |  XGBoost  |  SHAP  |  Scikit-Learn  |  Statsmodels  |  Pytest\n"
        "Academic Year: 2026"
    )
    r_m.font.size = Pt(10)
    r_m.font.color.rgb = MUTED

    doc.add_page_break()

    # =========================================================================
    # CERTIFICATE & DECLARATION PAGE
    # =========================================================================
    add_heading_1(doc, "Certificate & Declaration")
    add_body(
        doc,
        "This is to certify that the project entitled \"Machine Learning-Based Quantitative Trading System\" "
        "submitted in partial fulfillment of the requirements for the course Applied Predictive Analysis "
        "is an authentic record of original research, software engineering, and empirical backtesting "
        "carried out jointly by Aditya Singh (70%), Anhum (15%), and Tanveer (15%).",
    )
    add_body(
        doc,
        "All real-world historical datasets (AAPL, MSFT, NVDA, SPY, QQQ from 2018–2024) and stochastic "
        "synthetic simulations (Geometric Brownian Motion and Merton Jump-Diffusion) have been processed "
        "using strictly causal, leakage-free pipelines verified by 33 automated unit tests.",
    )

    p_sig = doc.add_paragraph()
    p_sig.paragraph_format.space_before = Pt(36)
    add_styled_table(
        doc,
        ["Submitted By", "Signature", "Evaluated By (Mentor / Professor)", "Signature"],
        [
            ["Aditya Singh (Lead)", "___________________", "Course Mentor / Examiner", "___________________"],
            ["Anhum", "___________________", "Date of Submission", "December 2026"],
            ["Tanveer", "___________________", "Repository Verified", "github.com/AdityaDs933/QUANT-TRADING"],
        ],
    )

    doc.add_page_break()

    # =========================================================================
    # TABLE OF CONTENTS
    # =========================================================================
    add_heading_1(doc, "Table of Contents")
    toc_items = [
        ("Chapter 1", "Executive Summary & Problem Statement"),
        ("Chapter 2", "System Architecture & Modular Software Design"),
        ("Chapter 3", "Dataset Architecture: Real-World & Synthetic Stochastic Markets"),
        ("Chapter 4", "Preprocessing, Stationarity Audit & Fractional Differentiation"),
        ("Chapter 5", "Exploratory Data Analysis & Stylized Empirical Facts"),
        ("Chapter 6", "Quantitative Feature Engineering & Triple-Barrier Labeling"),
        ("Chapter 7", "Data Leakage Prevention & Purged Walk-Forward Validation"),
        ("Chapter 8", "Machine Learning Models, Comparison & SHAP Interpretability"),
        ("Chapter 9", "Unsupervised Market Regime Detection (Causal Gaussian HMM)"),
        ("Chapter 10", "Trading Strategy, Dynamic Sizing & Realistic Backtesting"),
        ("Chapter 11", "Multi-Asset Empirical Results & Synthetic Stress Testing"),
        ("Chapter 12", "Software Verification, Limitations, Future Work & References"),
    ]
    add_styled_table(doc, ["Section", "Title"], toc_items)
    doc.add_page_break()

    # =========================================================================
    # CHAPTER 1
    # =========================================================================
    add_heading_1(doc, "Chapter 1: Executive Summary & Problem Statement")
    add_body(
        doc,
        "Applying machine learning to financial markets is fundamentally different from standard tabular or vision tasks. "
        "Financial time series exhibit extreme non-stationarity, low signal-to-noise ratios, heavy-tailed (leptokurtic) "
        "distributions, and abrupt structural regime shifts. Naive ML models trained on raw prices or evaluated with "
        "standard K-Fold cross-validation routinely produce illusory backtest profits that collapse in live trading.",
    )
    add_body(
        doc,
        "Our project builds an end-to-end, institutional-grade Quantitative Trading System in Python designed around "
        "four non-negotiable pillars: (1) Stationarity with memory preservation via Fractional Differentiation, "
        "(2) Strict leakage prevention via Purged & Embargoed Walk-Forward Cross-Validation, (3) Market regime awareness "
        "via Causal Gaussian Hidden Markov Models, and (4) Realistic friction-modeled backtesting with explicit "
        "brokerage commissions, slippage, and t+1 execution latency.",
    )
    add_styled_table(
        doc,
        ["Common Financial ML Pitfall", "Why Naive Systems Fail", "How Our System Solves It"],
        [
            ["Non-Stationarity (I(1))", "Raw prices drift into unseen ranges, breaking tree splits & linear models.", "Fractional Differentiation (d*=0.35) + scale-invariant feature ratios."],
            ["Lookahead Bias", "Scalers, backward-fills, or HMM smoothing leak future t+k data into t.", "Causal ffill, in-fold StandardScaler, forward-only HMM alpha_t, t+1 execution lag."],
            ["Overlapping Label Leakage", "K-Fold CV shuffles time and leaks 5-day forward target windows.", "PurgedWalkForwardCV enforcing a 10-day gap (purge=5 + embargo=5)."],
            ["Zero-Friction Illusion", "Ignoring commissions/slippage makes noisy high-turnover trades look profitable.", "10 bps commission + 5 bps slippage = 15 bps per turnover + deadband threshold."],
        ],
    )

    # =========================================================================
    # CHAPTER 2
    # =========================================================================
    add_heading_1(doc, "Chapter 2: System Architecture & Modular Software Design")
    add_body(
        doc,
        "The codebase is organized as a modular Python package enforced by Abstract Base Classes "
        "(BaseDataLoader, BaseQuantModel, BaseStrategy) in src/utils/base_interfaces.py and centralized YAML "
        "configuration in config/config.yaml.",
    )
    add_styled_table(
        doc,
        ["Module Path", "Responsibility", "Owner"],
        [
            ["config/config.yaml & src/utils/config_parser.py", "Centralized asset universe, indicator windows, CV & friction parameters.", "Aditya (70%)"],
            ["src/utils/finance_math.py", "Arithmetic vs. log returns, compounding, annualization, spreads.", "Aditya (70%)"],
            ["src/data/real_data_loader.py & preprocess.py", "yfinance Parquet caching, business-day alignment, spike clipping.", "Anhum (15%)"],
            ["src/data/synthetic_generator.py", "Geometric Brownian Motion & Merton Jump-Diffusion simulators.", "Aditya (70%)"],
            ["src/utils/stationarity.py", "Dual ADF + KPSS tests & Fractional Differentiation engine.", "Aditya (70%)"],
            ["src/utils/eda_engine.py & eda_plots.py", "Jarque-Bera, Engle ARCH LM, Rolling Beta/Sharpe, Drawdown, Plots.", "Aditya / Anhum"],
            ["src/features/indicators.py, alpha_factors.py, targets.py", "31 scale-invariant alpha factors & Triple-Barrier labeling.", "Anhum / Aditya"],
            ["src/utils/validation.py & src/features/selection.py", "PurgedWalkForwardCV & VIF/Rank IC in-fold FeatureSelector.", "Aditya (70%)"],
            ["src/models/ & src/utils/explainability.py", "Logistic, ElasticNet, RandomForest, XGBoost, SHAP & Causal HMM.", "Aditya (70%)"],
            ["src/strategy/ & src/backtest/", "Signal generator, Vol-Targeting/Kelly, Friction Backtester, VaR/CVaR, Stress Test.", "Aditya / Tanveer"],
            ["tests/ (6 modules, 33 unit tests)", "Automated verification of zero lookahead, math, models & backtester.", "Tanveer (15%)"],
        ],
    )

    # =========================================================================
    # CHAPTER 3
    # =========================================================================
    add_heading_1(doc, "Chapter 3: Dataset Architecture (Real-World & Synthetic)")
    add_heading_2(doc, "3.1 Real-World Market Universe")
    add_body(
        doc,
        "We acquired daily OHLCV market data from Yahoo Finance (2018-01-02 to 2024-12-30; 1,760 raw bars, "
        "aligned to 1,825 business-day bars) for three mega-cap equities (AAPL, MSFT, NVDA) and two macro ETF "
        "benchmarks (SPY, QQQ). All returns strictly use split- and dividend-adjusted Adj Close.",
    )
    add_heading_2(doc, "3.2 Synthetic Stochastic Processes")
    add_bullet(doc, "Geometric Brownian Motion (SYN_GBM): ", "dS_t = mu*S_t*dt + sigma*S_t*dW_t (1,513 bars; Gaussian baseline with kurtosis ~ 3.06).")
    add_bullet(doc, "Merton Jump-Diffusion (SYN_MERTON): ", "Adds compound Poisson jumps (lambda=0.15, mu_j=-0.06, sigma_j=0.12) to capture discontinuous crashes and leptokurtic fat tails (kurtosis > 6.5).")
    add_figure(doc, "normalized_prices.png", "Figure 3.1: Base-100 Normalized Price Trajectories across Real Equities and Benchmarks (2018–2024).")

    # =========================================================================
    # CHAPTER 4
    # =========================================================================
    add_heading_1(doc, "Chapter 4: Preprocessing, Stationarity & Fractional Differentiation")
    add_body(
        doc,
        "Raw prices are non-stationary random walks (I(1)), whereas integer returns (d=1) erase ~96% of long-term price memory. "
        "Using Marcos López de Prado's Fractional Differentiation (1 - B)^d, we find the minimum differentiation order d* "
        "that achieves ADF stationarity (p < 0.05) while preserving maximum correlation with historical price levels.",
    )
    add_styled_table(
        doc,
        ["Series", "ADF Stat", "ADF p-value", "KPSS Stat", "KPSS p-value", "Diagnosis"],
        [
            ["AAPL (Raw Price)", "+0.1770", "0.9709", "6.2342", "0.0100", "Non-Stationary / Unit Root (I(1))"],
            ["AAPL (Log Returns)", "-13.4185", "4.24e-25", "0.0678", "0.1000", "Strictly Stationary (I(0))"],
            ["SPY (Raw Price)", "+0.2775", "0.9763", "5.7717", "0.0100", "Non-Stationary / Unit Root (I(1))"],
            ["SPY (Log Returns)", "-12.2596", "9.14e-23", "0.0468", "0.1000", "Strictly Stationary (I(0))"],
            ["SYN_MERTON (Raw)", "-1.7020", "0.4301", "3.3860", "0.0100", "Non-Stationary / Unit Root (I(1))"],
            ["SYN_MERTON (Returns)", "-20.9388", "0.0000", "0.0958", "0.1000", "Strictly Stationary (I(0))"],
        ],
    )
    add_callout(
        doc,
        "Fractional Differentiation Breakthrough",
        "On AAPL, d* = 0.35 passes the ADF stationarity test (stat = -3.0096, p = 0.0340) while retaining 84.4% correlation "
        "with original price memory (vs. 4.0% at d=1.0). On SPY, d* = 0.40 achieves stationarity (p = 0.0232) with 82.3% memory.",
    )

    # =========================================================================
    # CHAPTER 5
    # =========================================================================
    add_heading_1(doc, "Chapter 5: Exploratory Data Analysis & Stylized Facts")
    add_styled_table(
        doc,
        ["Asset", "Ann. Return", "Ann. Vol", "Skewness", "Kurtosis", "ARCH LM Stat (p-val)", "Max Drawdown (Dur.)"],
        [
            ["AAPL", "28.61%", "29.99%", "-0.2205", "8.54", "309.4 (1.6e-60)", "-38.52% (368d)"],
            ["MSFT", "26.10%", "28.38%", "-0.2615", "10.52", "530.6 (1.3e-107)", "-37.15% (408d)"],
            ["NVDA", "56.90%", "50.15%", "-0.2494", "6.76", "136.2 (2.5e-24)", "-66.34% (387d)"],
            ["SPY", "13.27%", "19.18%", "-0.8104", "16.09", "695.3 (6.4e-143)", "—"],
            ["QQQ", "18.49%", "23.76%", "-0.5436", "9.31", "490.3 (5.1e-99)", "—"],
        ],
    )
    add_body(
        doc,
        "Every asset decisively rejects Gaussian normality (Jarque-Bera p < 1e-30), exhibits negative skewness, "
        "strong ARCH volatility clustering (p < 1e-24), and high cross-asset correlation (average pairwise correlation = 0.776).",
    )
    add_figure(doc, "return_distributions.png", "Figure 5.1: Empirical Return Distributions vs. Gaussian Fit (Fat-Tail Evidence).")
    add_figure(doc, "aapl_vol_clustering.png", "Figure 5.2: AAPL Daily Returns & 21-Day Rolling Volatility (ARCH Clustering).")
    add_figure(doc, "correlation_heatmap.png", "Figure 5.3: Cross-Asset Log Return Correlation Matrix (Avg. Pairwise = 0.776).")
    add_figure(doc, "underwater_drawdown.png", "Figure 5.4: Underwater Peak-to-Trough Drawdown Curves Across Universe.")

    # =========================================================================
    # CHAPTER 6
    # =========================================================================
    add_heading_1(doc, "Chapter 6: Quantitative Feature Engineering & Labeling")
    add_body(
        doc,
        "Our AlphaFactorEngine constructs 31 strictly causal, scale-invariant alpha factors (28 for synthetic assets) "
        "and 3 predictive targets across 1,621 valid aligned rows (34 total columns in data/processed/*_features.parquet).",
    )
    add_styled_table(
        doc,
        ["Factor Family", "Count", "Engineered Attributes"],
        [
            ["Returns & Lags", "7", "ret_1d, ret_5d, ret_10d, ret_21d, ret_63d, ret_lag1, ret_lag2"],
            ["Normalized Trend", "6", "price_ema20_ratio, price_ema50_ratio, price_ema200_ratio, ema10_ema50_spread, macd_norm, macd_hist_norm"],
            ["Mean Reversion", "4", "rsi_14, bb_pct_b, bb_width, price_zscore_20"],
            ["Range Volatility", "6", "vol_10d, vol_21d, vol_ratio_10_63, parkinson_vol_21d, garman_klass_vol_21d, atr_norm_14"],
            ["Volume & Flow", "4", "volume_zscore_20, obv_zscore_20, vwap_20_dev, cmf_20"],
            ["Fractional Diff", "1", "frac_diff_d35 (d = 0.35)"],
            ["Cross-Asset (vs SPY)", "3", "excess_ret_5d, excess_ret_21d, rolling_beta_63"],
            ["Predictive Targets", "3", "target_fwd_ret_5d, target_dir_5d, target_tb_5d (Triple-Barrier)"],
        ],
    )
    add_body(
        doc,
        "The Triple-Barrier Method (target_tb_5d) sets volatility-scaled profit-take (+1.5*sigma*sqrt(h)) and "
        "stop-loss (-1.5*sigma*sqrt(h)) barriers alongside a 5-day vertical expiration barrier, capturing path-dependent risk.",
    )

    # =========================================================================
    # CHAPTER 7
    # =========================================================================
    add_heading_1(doc, "Chapter 7: Leakage Prevention & Purged Walk-Forward Validation")
    add_bullet(doc, "Zero-Lookahead Perturbation Test: ", "Verified bit-for-bit equality of all features at t <= 250 when future prices/volumes (t > 250) are multiplied by 5x–10x.")
    add_bullet(doc, "PurgedWalkForwardCV: ", "5 chronological expanding splits with a strict 10-day gap (purge_window=5 + embargo_window=5) between training and testing.")
    add_bullet(doc, "In-Fold FeatureSelector: ", "Computes Spearman Rank IC, prunes multicollinear features with VIF > 10.0 via diag(R^-1), caps at 18 features, and fits StandardScaler strictly on each training fold.")

    # =========================================================================
    # CHAPTER 8
    # =========================================================================
    add_heading_1(doc, "Chapter 8: Machine Learning Models & SHAP Interpretability")
    add_body(
        doc,
        "Across 1,351 strictly Out-of-Sample (OOS) predictions on AAPL, linear baselines and bagged trees struggled around "
        "0.48–0.50 ROC-AUC, while regularized XGBoost achieved 0.5694 ROC-AUC, lowest Log-Loss (0.6837), and +0.0697 Rank IC.",
    )
    add_styled_table(
        doc,
        ["Model", "OOS Accuracy", "F1 Score", "OOS ROC-AUC", "OOS Log-Loss", "OOS Rank IC"],
        [
            ["Logistic_L2 (C=0.1)", "0.5211", "0.5752", "0.4914", "0.7754", "-0.0528"],
            ["ElasticNet (alpha=0.05)", "0.5278", "0.6585", "0.4849", "0.8580", "-0.0755"],
            ["RandomForest (max_depth=5)", "0.5174", "0.5642", "0.5021", "0.7117", "-0.0444"],
            ["XGBoost (Regularized)", "0.5248", "0.5479", "0.5694", "0.6837", "+0.0697"],
        ],
    )
    add_figure(doc, "tearsheet_model_comparison.png", "Figure 8.1: Out-of-Sample Model Comparison under 5-Fold Purged Walk-Forward CV (AAPL).")
    add_figure(doc, "shap_importance.png", "Figure 8.2: Global SHAP Feature Importance for Regularized XGBoost (Top Driver: vol_21d = 0.1579).")

    # =========================================================================
    # CHAPTER 9
    # =========================================================================
    add_heading_1(doc, "Chapter 9: Unsupervised Market Regime Detection (Causal HMM)")
    add_body(
        doc,
        "We implemented a pure-NumPy/SciPy 3-state Multivariate Gaussian Hidden Markov Model trained via Baum-Welch EM "
        "on volatility and trend features (vol_21d, parkinson_vol_21d, ret_21d, bb_width). Crucially, inference uses "
        "causal forward-only filtering alpha_t = P(S_t | O_{1:t}) to prevent future smoothing leakage. States are sorted "
        "by ascending volatility: Regime 0 (Calm: 966 days), Regime 1 (Normal: 587 days), Regime 2 (Crisis: 68 days on AAPL).",
    )
    add_figure(doc, "tearsheet_hmm_regimes.png", "Figure 9.1: Causal Gaussian HMM Regime Classification Overlaid on AAPL Price.")

    # =========================================================================
    # CHAPTER 10
    # =========================================================================
    add_heading_1(doc, "Chapter 10: Trading Strategy, Sizing & Realistic Backtesting")
    add_bullet(doc, "Deadband Signal Generation: ", "Enters Long (+1.0) only when XGBoost prob_up >= 0.51, preventing churning on uncertain predictions.")
    add_bullet(doc, "HMM Crisis Gating: ", "Scales capital allocation down to 35% (crisis_scale=0.35) whenever Regime 2 (Crisis) is active.")
    add_bullet(doc, "Volatility Targeting: ", "Dynamically sizes positions as w_t = min(1.0, 0.22 / realized_vol_t) to stabilize portfolio risk.")
    add_bullet(doc, "Microstructure Friction: ", "VectorizedBacktester enforces t+1 execution lag and deducts 10 bps commission + 5 bps slippage (15 bps total) per unit turnover.")

    # =========================================================================
    # CHAPTER 11
    # =========================================================================
    add_heading_1(doc, "Chapter 11: Multi-Asset Results & Synthetic Stress Testing")
    add_styled_table(
        doc,
        ["Asset", "XGB ROC-AUC", "XGB Rank IC", "Strat Cum. Ret", "Strat Vol (B&H)", "Strat Max DD (B&H)", "Strat CVaR 95% (B&H)", "Profit Factor"],
        [
            ["AAPL", "0.5694", "+0.0697", "+109.06%", "13.75% (30.72%)", "-19.05% (-31.43%)", "-2.01% (-4.33%)", "1.3241"],
            ["MSFT", "0.5591", "+0.1182", "+84.09%", "13.58% (29.48%)", "-21.14% (-37.15%)", "-2.10% (-4.19%)", "1.2711"],
            ["NVDA", "0.5216", "+0.0342", "+28.23%", "11.87% (51.61%)", "-16.74% (-66.34%)", "-1.78% (-6.79%)", "1.1935"],
        ],
    )
    add_figure(doc, "tearsheet_equity_and_drawdown.png", "Figure 11.1: AAPL Out-of-Sample Equity Curve, Underwater Drawdown & Allocation Weights (Net of 15 bps Friction).")
    add_figure(doc, "tearsheet_monthly_heatmap.png", "Figure 11.2: AAPL ML Strategy Monthly Net Returns Heatmap (%).")

    add_heading_2(doc, "11.1 Synthetic Black-Swan Stress Test (Frozen AAPL Model)")
    add_styled_table(
        doc,
        ["Scenario", "Strategy CAGR", "Benchmark CAGR", "Strategy Max DD", "Benchmark Max DD", "Strategy 95% CVaR"],
        [
            ["SYN_MERTON (Jump Crash)", "-4.61%", "-6.27%", "-40.78%", "-44.29%", "-2.10%"],
            ["SYN_GBM (Random Walk)", "-2.00%", "+0.30%", "-40.16%", "-34.55%", "-2.31%"],
        ],
    )

    # =========================================================================
    # CHAPTER 12
    # =========================================================================
    add_heading_1(doc, "Chapter 12: Verification, Limitations, Future Work & References")
    add_body(
        doc,
        "All 33 automated unit tests across 6 pytest modules pass in 5.96 seconds, verifying financial math, "
        "stochastic convergence, stationarity, zero lookahead bias, Purged CV gaps, VIF pruning, HMM ordering, "
        "and friction-aware backtest accounting.",
    )
    add_bullet(doc, "Limitations: ", "Daily bar resolution ignores intraday liquidity; long-only constraint limits bear-market profit; tech universe has high correlation (0.776).")
    add_bullet(doc, "Future Work: ", "Multi-asset cross-sectional long-short portfolios (equities, bonds, commodities, FX) and secondary meta-labeling for bet sizing.")
    add_bullet(doc, "References: ", "López de Prado (2018) Advances in Financial Machine Learning; Merton (1976) JFE; Parkinson (1980); Garman & Klass (1980); Lundberg & Lee (2017) SHAP; Engle (1982) Econometrica.")

    OUT_PATH.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT_PATH)
    print(f"[SUCCESS] Project file generated at: {OUT_PATH.resolve()}")


if __name__ == "__main__":
    build_project_file()
