"""Generate a sample company PDF for testing the credit analysis agents.

This script creates a PDF containing:
  - Company overview / description
  - Income Statement (3 years)
  - Cash Flow Statement (3 years)
  - Balance Sheet (3 years)

Usage:
    pip install fpdf2
    python -m decision_agentic.examples.generate_pdf
"""

from __future__ import annotations

from pathlib import Path

try:
    from fpdf import FPDF
except ImportError:
    raise ImportError(
        "fpdf2 is required to generate PDFs. Install with: pip install fpdf2"
    )


def generate_company_pdf(output_path: Path | str = "sample_company.pdf") -> Path:
    """Generate a sample company financial report PDF."""
    output_path = Path(output_path)
    pdf = FPDF()
    pdf.set_auto_page_break(auto=True, margin=15)

    # ── Page 1: Company Overview ─────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 20)
    pdf.cell(0, 15, "TechNova Industries Inc.", ln=True, align="C")
    pdf.set_font("Helvetica", "", 10)
    pdf.cell(0, 8, "Annual Financial Report - Fiscal Year 2024", ln=True, align="C")
    pdf.ln(10)

    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "1. Company Overview", ln=True)
    pdf.set_font("Helvetica", "", 10)
    overview = (
        "TechNova Industries Inc. is a multinational technology and industrial "
        "conglomerate headquartered in Frankfurt, Germany, with operations spanning "
        "45 countries. Founded in 1987, the company operates across four main business "
        "segments: (1) Advanced Manufacturing Solutions, (2) Digital Infrastructure "
        "Services, (3) Renewable Energy Systems, and (4) Enterprise Software.\n\n"
        "As of December 31, 2024, TechNova employs approximately 82,000 people "
        "worldwide and is listed on the Frankfurt Stock Exchange (ticker: TNV) with "
        "a market capitalization of EUR 34.2 billion. The company's largest shareholders "
        "include the Muller Family Trust (18.3%), BlackRock Inc. (7.2%), and Vanguard "
        "Group (5.8%), with a free float of approximately 68.7%.\n\n"
        "Under the leadership of CEO Dr. Helena Fischer (appointed 2019), TechNova "
        "has pursued an aggressive digital transformation strategy, investing over "
        "EUR 4.5 billion in R&D over the past three years. Key recent developments "
        "include the EUR 2.1 billion acquisition of CloudBridge Solutions (Q2 2024) "
        "and the divestiture of the legacy Telecom Hardware division for EUR 890 million "
        "(Q4 2024).\n\n"
        "TechNova holds an ESG rating of AA from MSCI and a Sustainalytics risk score "
        "of 15.2 (Low Risk). The company has committed to carbon neutrality by 2030 "
        "and currently sources 72% of its energy from renewable sources."
    )
    pdf.multi_cell(0, 5, overview)
    pdf.ln(5)

    # ── Page 2: Income Statement ─────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "2. Consolidated Income Statement (EUR millions)", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 9)
    col_w = [80, 35, 35, 35]
    headers = ["", "FY 2024", "FY 2023", "FY 2022"]
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    income_data = [
        ("Revenue", "28,450", "25,120", "22,890"),
        ("Cost of Goods Sold", "(17,640)", "(15,825)", "(14,590)"),
        ("Gross Profit", "10,810", "9,295", "8,300"),
        ("Gross Margin (%)", "38.0%", "37.0%", "36.3%"),
        ("", "", "", ""),
        ("Operating Expenses", "(6,120)", "(5,530)", "(5,210)"),
        ("  - R&D Expenses", "(1,850)", "(1,580)", "(1,370)"),
        ("  - SG&A Expenses", "(3,420)", "(3,150)", "(2,990)"),
        ("  - Other Operating", "(850)", "(800)", "(850)"),
        ("EBITDA", "6,240", "5,180", "4,490"),
        ("EBITDA Margin (%)", "21.9%", "20.6%", "19.6%"),
        ("Depreciation & Amort.", "(1,550)", "(1,415)", "(1,400)"),
        ("EBIT (Operating Profit)", "4,690", "3,765", "3,090"),
        ("EBIT Margin (%)", "16.5%", "15.0%", "13.5%"),
        ("", "", "", ""),
        ("Financial Income", "180", "145", "120"),
        ("Financial Expenses", "(620)", "(580)", "(540)"),
        ("Net Interest", "(440)", "(435)", "(420)"),
        ("", "", "", ""),
        ("Profit Before Tax", "4,250", "3,330", "2,670"),
        ("Income Tax Expense", "(1,062)", "(832)", "(668)"),
        ("Effective Tax Rate", "25.0%", "25.0%", "25.0%"),
        ("Net Profit", "3,188", "2,498", "2,003"),
        ("Net Profit Margin (%)", "11.2%", "9.9%", "8.7%"),
    ]

    for row in income_data:
        pdf.set_font("Helvetica", "B" if row[0] in ("Gross Profit", "EBITDA", "EBIT (Operating Profit)", "Net Profit", "Revenue") else "", 9)
        for i, val in enumerate(row):
            pdf.cell(col_w[i], 6, val, border=1 if row[0] else 0, align="R" if i > 0 else "L")
        pdf.ln()

    # ── Page 3: Cash Flow Statement ──────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "3. Consolidated Cash Flow Statement (EUR millions)", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 9)
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    cashflow_data = [
        ("OPERATING ACTIVITIES", "", "", ""),
        ("Net Profit", "3,188", "2,498", "2,003"),
        ("Depreciation & Amort.", "1,550", "1,415", "1,400"),
        ("Share-based compensation", "210", "185", "160"),
        ("Changes in Working Capital", "(380)", "(290)", "(210)"),
        ("  - Accounts Receivable", "(420)", "(310)", "(180)"),
        ("  - Inventories", "(180)", "(140)", "(120)"),
        ("  - Accounts Payable", "220", "160", "90"),
        ("Other Operating Items", "95", "72", "55"),
        ("Cash from Operations", "4,663", "3,880", "3,408"),
        ("", "", "", ""),
        ("INVESTING ACTIVITIES", "", "", ""),
        ("Capital Expenditures", "(2,280)", "(1,890)", "(1,650)"),
        ("Acquisitions (net of cash)", "(2,100)", "(450)", "(320)"),
        ("Proceeds from Divestitures", "890", "150", "80"),
        ("Other Investing", "(120)", "(85)", "(65)"),
        ("Cash from Investing", "(3,610)", "(2,275)", "(1,955)"),
        ("", "", "", ""),
        ("FINANCING ACTIVITIES", "", "", ""),
        ("Proceeds from Borrowings", "1,800", "500", "300"),
        ("Repayment of Borrowings", "(1,200)", "(850)", "(780)"),
        ("Dividends Paid", "(960)", "(820)", "(720)"),
        ("Share Buybacks", "(500)", "(350)", "(200)"),
        ("Lease Payments", "(280)", "(250)", "(220)"),
        ("Other Financing", "(45)", "(30)", "(25)"),
        ("Cash from Financing", "(1,185)", "(1,800)", "(1,645)"),
        ("", "", "", ""),
        ("Net Change in Cash", "(132)", "(195)", "(192)"),
        ("Cash at Beginning", "2,840", "3,035", "3,227"),
        ("Cash at End of Period", "2,708", "2,840", "3,035"),
        ("", "", "", ""),
        ("Free Cash Flow", "2,383", "1,990", "1,758"),
    ]

    for row in cashflow_data:
        is_header_row = row[0] in ("OPERATING ACTIVITIES", "INVESTING ACTIVITIES", "FINANCING ACTIVITIES")
        is_total = row[0] in ("Cash from Operations", "Cash from Investing", "Cash from Financing", "Free Cash Flow", "Net Change in Cash", "Cash at End of Period")
        pdf.set_font("Helvetica", "B" if is_header_row or is_total else "", 9)
        for i, val in enumerate(row):
            pdf.cell(col_w[i], 6, val, border=1 if row[0] and not is_header_row else 0, align="R" if i > 0 else "L")
        pdf.ln()

    # ── Page 4: Balance Sheet ────────────────────────────
    pdf.add_page()
    pdf.set_font("Helvetica", "B", 14)
    pdf.cell(0, 10, "4. Consolidated Balance Sheet (EUR millions)", ln=True)
    pdf.ln(3)

    pdf.set_font("Helvetica", "B", 9)
    for i, h in enumerate(headers):
        pdf.cell(col_w[i], 7, h, border=1, align="C")
    pdf.ln()

    pdf.set_font("Helvetica", "", 9)
    balance_data = [
        ("ASSETS", "", "", ""),
        ("Cash & Equivalents", "2,708", "2,840", "3,035"),
        ("Short-term Investments", "450", "380", "320"),
        ("Accounts Receivable", "4,250", "3,830", "3,520"),
        ("Inventories", "3,180", "3,000", "2,860"),
        ("Other Current Assets", "820", "740", "680"),
        ("Total Current Assets", "11,408", "10,790", "10,415"),
        ("", "", "", ""),
        ("Property, Plant & Equip.", "8,950", "8,200", "7,680"),
        ("Goodwill & Intangibles", "12,450", "10,800", "10,520"),
        ("Right-of-Use Assets", "1,850", "1,720", "1,580"),
        ("Other Non-Current Assets", "1,340", "1,190", "1,050"),
        ("Total Non-Current Assets", "24,590", "21,910", "20,830"),
        ("TOTAL ASSETS", "35,998", "32,700", "31,245"),
        ("", "", "", ""),
        ("LIABILITIES", "", "", ""),
        ("Accounts Payable", "3,420", "3,200", "3,040"),
        ("Short-term Debt", "2,100", "1,800", "1,650"),
        ("Other Current Liabilities", "2,850", "2,620", "2,480"),
        ("Total Current Liabilities", "8,370", "7,620", "7,170"),
        ("", "", "", ""),
        ("Long-term Debt", "8,200", "7,600", "7,950"),
        ("Lease Liabilities", "1,650", "1,520", "1,380"),
        ("Pension Obligations", "1,280", "1,150", "1,080"),
        ("Other Non-Current Liab.", "980", "870", "790"),
        ("Total Non-Current Liab.", "12,110", "11,140", "11,200"),
        ("TOTAL LIABILITIES", "20,480", "18,760", "18,370"),
        ("", "", "", ""),
        ("EQUITY", "", "", ""),
        ("Share Capital", "2,500", "2,500", "2,500"),
        ("Retained Earnings", "11,818", "10,090", "9,132"),
        ("Other Reserves", "1,200", "1,350", "1,243"),
        ("TOTAL EQUITY", "15,518", "13,940", "12,875"),
        ("TOTAL LIAB. & EQUITY", "35,998", "32,700", "31,245"),
    ]

    for row in balance_data:
        is_header_row = row[0] in ("ASSETS", "LIABILITIES", "EQUITY")
        is_total = "Total" in row[0] or "TOTAL" in row[0]
        pdf.set_font("Helvetica", "B" if is_header_row or is_total else "", 9)
        for i, val in enumerate(row):
            pdf.cell(col_w[i], 6, val, border=1 if row[0] and not is_header_row else 0, align="R" if i > 0 else "L")
        pdf.ln()

    # ── Save ─────────────────────────────────────────────
    pdf.output(str(output_path))
    print(f"✅ Generated sample PDF: {output_path.resolve()}")
    return output_path


if __name__ == "__main__":
    output = Path(__file__).resolve().parent / "sample_company.pdf"
    generate_company_pdf(output)
