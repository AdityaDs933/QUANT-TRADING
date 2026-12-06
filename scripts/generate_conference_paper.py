"""
IEEE-Style Two-Column Conference Paper Generator
Generates reports/Quantitative_Trading_Conference_Paper.pdf
"""

from pathlib import Path
from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_JUSTIFY, TA_LEFT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import inch
from reportlab.platypus import (
    BaseDocTemplate,
    Frame,
    FrameBreak,
    Image,
    NextPageTemplate,
    PageTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle,
)

FIG_DIR = Path("reports/figures")
CONF_PDF = Path("reports/Quantitative_Trading_Conference_Paper.pdf")

NAVY = colors.HexColor("#0F294A")
BORDER = colors.HexColor("#CBD5E1")
LIGHT_BG = colors.HexColor("#F8FAFC")


def draw_conf_footer(canvas, doc):
    canvas.saveState()
    w, h = A4
    canvas.setFont("Times-Roman", 8)
    canvas.setFillColor(colors.HexColor("#475569"))
    canvas.drawString(0.6 * inch, 0.42 * inch, "IEEE-Style Technical Conference Paper — Applied Predictive Analysis (2026)")
    canvas.drawRightString(w - 0.6 * inch, 0.42 * inch, f"Page {doc.page}")
    canvas.restoreState()


def make_compact_table(data, col_widths):
    t = Table(data, colWidths=col_widths, repeatRows=1)
    t.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, 0), NAVY),
                ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
                ("FONTNAME", (0, 0), (-1, 0), "Times-Bold"),
                ("FONTSIZE", (0, 0), (-1, 0), 7.2),
                ("FONTNAME", (0, 1), (-1, -1), "Times-Roman"),
                ("FONTSIZE", (0, 1), (-1, -1), 7.0),
                ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, LIGHT_BG]),
                ("GRID", (0, 0), (-1, -1), 0.35, BORDER),
                ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
                ("LEFTPADDING", (0, 0), (-1, -1), 3),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 2.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 2.5),
            ]
        )
    )
    return t


def add_col_fig(story, filename, caption, styles, col_w=3.25 * inch):
    p = FIG_DIR / filename
    if not p.exists():
        return
    with PILImage.open(p) as im:
        iw, ih = im.size
    aspect = ih / float(iw)
    w = col_w
    h = w * aspect
    if h > 2.25 * inch:
        h = 2.25 * inch
        w = h / aspect
    story.append(Spacer(1, 4))
    img = Image(str(p), width=w, height=h)
    img.hAlign = "CENTER"
    story.append(img)
    story.append(Paragraph(f"<i>{caption}</i>", styles["ConfCap"]))
    story.append(Spacer(1, 5))


def build_conference_paper():
    CONF_PDF.parent.mkdir(parents=True, exist_ok=True)
    w, h = A4
    margin_x = 0.55 * inch
    margin_y = 0.60 * inch
    col_gap = 0.24 * inch
    usable_w = w - 2 * margin_x
    col_w = (usable_w - col_gap) / 2.0

    # Page 1: Top banner frame (Title + Authors + Abstract) + 2 columns below
    banner_h = 2.55 * inch
    lower_h = h - 2 * margin_y - banner_h - 0.1 * inch

    p1_frames = [
        Frame(margin_x, h - margin_y - banner_h, usable_w, banner_h, id="banner", topPadding=0, bottomPadding=0),
        Frame(margin_x, margin_y, col_w, lower_h, id="p1_left", topPadding=0, bottomPadding=0),
        Frame(margin_x + col_w + col_gap, margin_y, col_w, lower_h, id="p1_right", topPadding=0, bottomPadding=0),
    ]
    # Subsequent pages: Full-height 2 columns
    full_col_h = h - 2 * margin_y
    p2_frames = [
        Frame(margin_x, margin_y, col_w, full_col_h, id="p2_left", topPadding=0, bottomPadding=0),
        Frame(margin_x + col_w + col_gap, margin_y, col_w, full_col_h, id="p2_right", topPadding=0, bottomPadding=0),
    ]

    doc = BaseDocTemplate(
        str(CONF_PDF),
        pagesize=A4,
        title="Leak-Free Regime-Aware Quantitative Trading Using Machine Learning",
        author="Aditya Singh, Anhum, Tanveer",
    )
    doc.addPageTemplates(
        [
            PageTemplate(id="FirstPage", frames=p1_frames, onPage=draw_conf_footer),
            PageTemplate(id="TwoCol", frames=p2_frames, onPage=draw_conf_footer),
        ]
    )

    styles = getSampleStyleSheet()
    styles.add(ParagraphStyle("ConfTitle", fontName="Times-Bold", fontSize=16, leading=19, alignment=TA_CENTER, textColor=NAVY, spaceAfter=6))
    styles.add(ParagraphStyle("ConfAuth", fontName="Times-Roman", fontSize=9.5, leading=12, alignment=TA_CENTER, spaceAfter=8))
    styles.add(ParagraphStyle("ConfAbs", fontName="Times-Roman", fontSize=8.6, leading=11.5, alignment=TA_JUSTIFY, spaceAfter=5))
    styles.add(ParagraphStyle("SecHdr", fontName="Times-Bold", fontSize=10, leading=12, textColor=NAVY, spaceBefore=7, spaceAfter=3))
    styles.add(ParagraphStyle("SubHdr", fontName="Times-BoldItalic", fontSize=9, leading=11, spaceBefore=4, spaceAfter=2))
    styles.add(ParagraphStyle("ConfBody", fontName="Times-Roman", fontSize=8.6, leading=11.2, alignment=TA_JUSTIFY, spaceAfter=4))
    styles.add(ParagraphStyle("ConfCap", fontName="Times-Italic", fontSize=7.5, leading=9.5, alignment=TA_CENTER, textColor=colors.HexColor("#475569"), spaceBefore=2))
    styles.add(ParagraphStyle("ConfRef", fontName="Times-Roman", fontSize=7.6, leading=10, alignment=TA_JUSTIFY, spaceAfter=2.5))

    story = []

    # --- BANNER FRAME ---
    story.append(Paragraph("A Leak-Free, Regime-Aware Quantitative Trading System Using<br/>Fractional Differentiation, XGBoost, and Causal Hidden Markov Models", styles["ConfTitle"]))
    story.append(
        Paragraph(
            "<b>Aditya Singh</b><sup>1</sup> (Lead Quant &amp; ML Architect, 70%), "
            "<b>Anhum</b><sup>2</sup> (Data Engineering, 15%), "
            "<b>Tanveer</b><sup>3</sup> (EDA &amp; Verification, 15%)<br/>"
            "<i>Department of Applied Predictive Analysis  |  Repository: github.com/AdityaDs933/QUANT-TRADING</i>",
            styles["ConfAuth"],
        )
    )
    story.append(
        Paragraph(
            "<b><i>Abstract</i>—Machine learning models applied to financial time series frequently fail out-of-sample due to non-stationarity, "
            "lookahead bias, overlapping label leakage in standard cross-validation, and zero-friction backtesting assumptions. "
            "We present a modular, production-grade quantitative trading system in Python that addresses these engineering and econometric "
            "pitfalls simultaneously. Using 7 years of daily OHLCV market data (2018–2024) across AAPL, MSFT, NVDA, SPY, and QQQ alongside "
            "synthetic Geometric Brownian Motion and Merton Jump-Diffusion stress-test paths, we show that Fractional Differentiation (d* = 0.35) "
            "achieves ADF stationarity (p = 0.034) while retaining 84.4% price memory. Evaluated strictly out-of-sample under 5-fold Purged "
            "Walk-Forward Cross-Validation (10-day purge+embargo gap, N = 1,351), regularized XGBoost achieves 0.5694 ROC-AUC and +0.0697 Rank IC "
            "on AAPL (+0.1182 Rank IC on MSFT), outperforming Logistic, ElasticNet, and Random Forest baselines. Integrating a pure-NumPy causal "
            "Gaussian HMM regime filter and volatility-targeted sizing under 15 bps transaction friction and t+1 execution lag reduces annualized "
            "volatility by 55.2% (13.75% vs. 30.72%), cuts Maximum Drawdown by 39.4% (-19.05% vs. -31.43%), and halves 95% CVaR (-2.01% vs. -4.33%).</b>",
            styles["ConfAbs"],
        )
    )
    story.append(
        Paragraph(
            "<b><i>Index Terms</i>—Algorithmic Trading, Fractional Differentiation, Purged Cross-Validation, XGBoost, SHAP, Hidden Markov Models, Risk Attribution.</b>",
            styles["ConfAbs"],
        )
    )
    story.append(NextPageTemplate("TwoCol"))
    story.append(FrameBreak())

    # --- SECTION I ---
    story.append(Paragraph("I. INTRODUCTION", styles["SecHdr"]))
    story.append(
        Paragraph(
            "Quantitative finance sits at the intersection of stochastic calculus, statistical learning, and high-reliability "
            "software engineering. Unlike stationary vision or NLP benchmarks, equity markets exhibit low signal-to-noise ratios, "
            "leptokurtic fat tails, conditional heteroskedasticity (ARCH effects), and abrupt macro regime shifts. "
            "A software engineer building a trading system must treat data leakage as a critical systems bug: even a single "
            "unshifted scaler or backward-filled holiday invalidates an entire backtest.",
            styles["ConfBody"],
        )
    )
    story.append(
        Paragraph(
            "This paper details the architecture, mathematical foundations, and empirical validation of our end-to-end ML trading "
            "system, verified by 33 automated unit tests including a bit-for-bit zero-lookahead perturbation invariant.",
            styles["ConfBody"],
        )
    )

    # --- SECTION II ---
    story.append(Paragraph("II. SYSTEM ARCHITECTURE &amp; ENGINEERING DESIGN", styles["SecHdr"]))
    story.append(
        Paragraph(
            "The system enforces clean separation of concerns via Abstract Base Classes (BaseDataLoader, BaseQuantModel, BaseStrategy) "
            "in src/utils/base_interfaces.py and centralized YAML configuration (config/config.yaml). Data flows strictly unidirectionally: "
            "(1) yfinance Parquet ingestion &amp; stochastic simulation, (2) causal preprocessing &amp; fractional differentiation, "
            "(3) 31 scale-invariant alpha factors &amp; Triple-Barrier labeling, (4) PurgedWalkForwardCV &amp; in-fold VIF pruning, "
            "(5) ML inference &amp; SHAP attribution, (6) causal HMM regime gating &amp; volatility targeting, and (7) friction-modeled "
            "backtesting with t+1 execution lag.",
            styles["ConfBody"],
        )
    )

    # --- SECTION III ---
    story.append(Paragraph("III. DATASETS &amp; STYLIZED EMPIRICAL FACTS", styles["SecHdr"]))
    story.append(
        Paragraph(
            "We ingest daily OHLCV bars (2018-01-02 to 2024-12-30; 1,825 business-day aligned rows) for AAPL, MSFT, NVDA, SPY, and QQQ "
            "using split/dividend-adjusted Adj Close. We also generate 1,513-bar synthetic paths via Geometric Brownian Motion (SYN_GBM) "
            "and Merton Jump-Diffusion (SYN_MERTON) to stress-test black-swan tail risk.",
            styles["ConfBody"],
        )
    )
    story.append(
        make_compact_table(
            [
                ["Asset", "Ann.Vol", "Skew", "Kurt.", "ARCH LM (p-val)", "Max DD"],
                ["AAPL", "29.99%", "-0.22", "8.54", "309.4 (1.6e-60)", "-38.52%"],
                ["MSFT", "28.38%", "-0.26", "10.52", "530.6 (1.3e-107)", "-37.15%"],
                ["NVDA", "50.15%", "-0.25", "6.76", "136.2 (2.5e-24)", "-66.34%"],
                ["SPY", "19.18%", "-0.81", "16.09", "695.3 (6.4e-143)", "—"],
            ],
            col_widths=[0.50 * inch, 0.55 * inch, 0.42 * inch, 0.45 * inch, 0.85 * inch, 0.55 * inch],
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "All assets reject Gaussian normality (Jarque-Bera p &lt; 1e-30), exhibit significant ARCH volatility clustering, "
            "and share an average pairwise correlation of 0.776.",
            styles["ConfBody"],
        )
    )
    add_col_fig(story, "correlation_heatmap.png", "Fig. 1. Cross-asset log-return correlation matrix (2018–2024).", styles)

    # --- SECTION IV ---
    story.append(Paragraph("IV. STATIONARITY &amp; FRACTIONAL DIFFERENTIATION", styles["SecHdr"]))
    story.append(
        Paragraph(
            "Raw prices are I(1) unit roots (AAPL ADF p = 0.9709), while integer returns (d=1) erase 96% of price memory. "
            "Using fixed-width binomial expansion (1 - B)^d, we sweep d in [0, 1] and identify d* = 0.35 for AAPL (ADF p = 0.0340), "
            "preserving 84.4% correlation with historical price memory while satisfying ML stationarity requirements.",
            styles["ConfBody"],
        )
    )

    # --- SECTION V ---
    story.append(Paragraph("V. FEATURE ENGINEERING &amp; LEAKAGE SHIELD", styles["SecHdr"]))
    story.append(
        Paragraph(
            "AlphaFactorEngine produces 31 dimensionless features across returns, normalized EMA/MACD ratios, Wilder's RSI, "
            "Bollinger Bands, Parkinson &amp; Garman-Klass range volatility, OBV/VWAP/CMF order flow, frac_diff_d35, and SPY-relative "
            "alpha. A perturbation test (multiplying future prices t &gt; 250 by 5x–10x) verifies bit-for-bit equality for t &lt;= 250. "
            "PurgedWalkForwardCV enforces a 10-day gap (purge=5 + embargo=5) across 5 chronological folds, while FeatureSelector "
            "prunes VIF &gt; 10 and fits StandardScaler strictly inside each training fold.",
            styles["ConfBody"],
        )
    )

    # --- SECTION VI ---
    story.append(Paragraph("VI. MODEL EVALUATION &amp; SHAP ATTRIBUTION", styles["SecHdr"]))
    story.append(
        make_compact_table(
            [
                ["Model (AAPL OOS)", "Acc.", "ROC-AUC", "LogLoss", "Rank IC"],
                ["Logistic_L2", "0.5211", "0.4914", "0.7754", "-0.0528"],
                ["ElasticNet", "0.5278", "0.4849", "0.8580", "-0.0755"],
                ["RandomForest", "0.5174", "0.5021", "0.7117", "-0.0444"],
                ["XGBoost (Reg.)", "0.5248", "0.5694", "0.6837", "+0.0697"],
            ],
            col_widths=[1.05 * inch, 0.50 * inch, 0.60 * inch, 0.58 * inch, 0.58 * inch],
        )
    )
    add_col_fig(story, "tearsheet_model_comparison.png", "Fig. 2. Purged Walk-Forward OOS performance across 4 model families (AAPL).", styles)
    add_col_fig(story, "shap_importance.png", "Fig. 3. Global SHAP attributions (Top driver: vol_21d = 0.1579).", styles)

    # --- SECTION VII ---
    story.append(Paragraph("VII. CAUSAL HMM REGIMES &amp; FRICTION BACKTEST", styles["SecHdr"]))
    story.append(
        Paragraph(
            "To avoid C++ build issues on Python 3.14 and prevent future smoothing leakage, we implemented a pure-NumPy 3-state "
            "Gaussian HMM (Baum-Welch EM) using causal forward-only filtering alpha_t = P(S_t | O_{1:t}). States sort automatically "
            "by volatility (Calm: 966d, Normal: 587d, Crisis: 68d on AAPL). MLSignalGenerator applies a 0.51 probability deadband, "
            "scales exposure to 35% in Crisis regimes, and pairs with Volatility Targeting (target_vol = 22%). VectorizedBacktester "
            "enforces t+1 execution lag and deducts 15 bps total friction (10 bps commission + 5 bps slippage) per unit turnover.",
            styles["ConfBody"],
        )
    )
    add_col_fig(story, "tearsheet_hmm_regimes.png", "Fig. 4. Causal Gaussian HMM regimes overlaid on AAPL price.", styles)
    add_col_fig(story, "tearsheet_equity_and_drawdown.png", "Fig. 5. AAPL OOS Equity Curve, Underwater Drawdown & Allocation Weights.", styles)

    story.append(
        make_compact_table(
            [
                ["Asset (Net 15bps)", "Cum.Ret", "Vol (B&H)", "MaxDD (B&H)", "CVaR95 (B&H)"],
                ["AAPL", "+109.1%", "13.8% (30.7%)", "-19.1% (-31.4%)", "-2.0% (-4.3%)"],
                ["MSFT", "+84.1%", "13.6% (29.5%)", "-21.1% (-37.2%)", "-2.1% (-4.2%)"],
                ["NVDA", "+28.2%", "11.9% (51.6%)", "-16.7% (-66.3%)", "-1.8% (-6.8%)"],
            ],
            col_widths=[0.85 * inch, 0.55 * inch, 0.65 * inch, 0.68 * inch, 0.62 * inch],
        )
    )
    story.append(Spacer(1, 3))
    story.append(
        Paragraph(
            "On SYN_MERTON jump-crash stress tests, the frozen AAPL pipeline achieved -4.61% CAGR vs. -6.27% benchmark and "
            "-40.78% MDD vs. -44.29% benchmark.",
            styles["ConfBody"],
        )
    )

    # --- SECTION VIII ---
    story.append(Paragraph("VIII. CONCLUSION &amp; SOFTWARE VERIFICATION", styles["SecHdr"]))
    story.append(
        Paragraph(
            "All 33 pytest unit tests pass in 5.96s, validating financial math, zero-lookahead invariants, purged CV gaps, "
            "VIF pruning, HMM ordering, and friction accounting. Across AAPL, MSFT, and NVDA, our architecture cuts volatility by "
            "54%–77%, reduces Maximum Drawdown by 39%–75%, and halves daily tail risk (CVaR 95%). Future work will extend this "
            "framework to multi-asset long-short portfolios and meta-labeling.",
            styles["ConfBody"],
        )
    )

    # --- REFERENCES ---
    story.append(Paragraph("REFERENCES", styles["SecHdr"]))
    story.append(Paragraph("[1] M. Lopez de Prado, <i>Advances in Financial Machine Learning</i>. Wiley, 2018.", styles["ConfRef"]))
    story.append(Paragraph("[2] R. C. Merton, \"Option pricing when underlying stock returns are discontinuous,\" <i>J. Financial Economics</i>, 1976.", styles["ConfRef"]))
    story.append(Paragraph("[3] M. Parkinson, \"The extreme value method for estimating the variance of the rate of return,\" <i>J. Business</i>, 1980.", styles["ConfRef"]))
    story.append(Paragraph("[4] S. Lundberg &amp; S.-I. Lee, \"A unified approach to interpreting model predictions (SHAP),\" <i>NeurIPS</i>, 2017.", styles["ConfRef"]))
    story.append(Paragraph("[5] R. F. Engle, \"Autoregressive conditional heteroscedasticity (ARCH),\" <i>Econometrica</i>, 1982.", styles["ConfRef"]))

    doc.build(story)
    print(f"[SUCCESS] IEEE-style Conference Paper generated at: {CONF_PDF.resolve()}")


if __name__ == "__main__":
    build_conference_paper()
