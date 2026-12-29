#!/usr/bin/env python3
"""Build the second-coding workbook for Nicola (analysis/kits/kappa-sample).

One Excel file, four sheets:
  Code           the 115 papers with the abstract, a role dropdown (R1-R6),
                 eight yes/no dimension dropdowns, and a notes column
  Instructions   half a page
  Definitions    the role table and the eight dimensions, with the decision rule
  Worked examples  three sample codings with the reasoning spelled out

The coder fills one dropdown per row (role) and eight yes/no cells (dimensions);
nothing is typed except optional notes. Data validation prevents invalid codes.
Returning the file is enough: verify-kappa.py --xlsx reads it directly.

Usage:  python3 analysis/scripts/make_second_coding_workbook.py
"""
import os
import sys

from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.worksheet.datavalidation import DataValidation

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
SAMPLE = os.path.join(ROOT, "kits", "kappa-sample", "sample-papers.csv")
OUT = os.path.join(ROOT, "kits", "kappa-sample", "second-coding-workbook.xlsx")

ROLES = ["R1", "R2", "R3", "R4", "R5", "R6"]
ROLE_DEFS = {
    "R1": "Assessment — measures how compression changes an ethical property",
    "R2": "Ethics-aware compression — compression method with an ethical constraint or objective",
    "R3": "Instrument — compression used to reach an ethical goal (unlearning, debiasing, interpretable students, watermarking)",
    "R4": "Attack vector/target — attacks on compressed models, attacks built with compression",
    "R5": "Enabler — compression enables an ethical outcome (privacy by locality, low energy, access)",
    "R6": "Survey/position paper",
}
DIMS = ["Fairness & bias", "Privacy & data protection", "Security & robustness",
        "Safety & harmful content", "Transparency & explainability",
        "Trustworthiness, accountability & governance",
        "Environmental sustainability", "Social impact, access & inclusion"]

DIM_RULES = {
    "Fairness & bias": "Code when the paper studies or engineers group disparities (fairness, bias, discrimination). Do NOT code for statistical bias (inductive bias, weight bias).",
    "Privacy & data protection": "Code when privacy is analysed or engineered: differential privacy, membership inference, leakage, unlearning, secure computation, data protection. Do NOT code when 'privacy-preserving' only describes federated learning.",
    "Security & robustness": "Code for attacks and defences: adversarial, backdoors, poisoning, model stealing/extraction, watermarking, IP protection.",
    "Safety & harmful content": "Code for toxicity, harmful content, safety alignment, guardrails. Do NOT code when toxicity only names the task (a toxicity detector is EC2).",
    "Transparency & explainability": "Code when interpretability is studied or engineered as a goal. Do NOT code when explainability is only a pruning criterion (EC1).",
    "Trustworthiness, accountability & governance": "Code for trustworthiness, responsibility, governance, regulation, auditing, ethics frameworks.",
    "Environmental sustainability": "Code for energy, carbon, green AI, life-cycle impact.",
    "Social impact, access & inclusion": "Code for access, inclusion, digital divide, low-resource settings, affordability.",
}

EXAMPLES = [
    ("Privacy-Preserving Federated Learning via Knowledge Distillation",
     "The paper uses knowledge distillation inside federated learning so that raw data never leaves the clients, and analyses the privacy guarantees.",
     "R3", {"Privacy & data protection": "yes"},
     "Distillation is the instrument that reaches the privacy goal: R3. Privacy is engineered (the guarantee is analysed), not just a descriptor: code Privacy."),
    ("Fair Pruning for Dermatology: Enforcing Equalized Odds under a Sparsity Budget",
     "The paper proposes a pruning method that treats equalized-odds gaps as an explicit constraint during sparsification.",
     "R2", {"Fairness & bias": "yes"},
     "Compression with a fairness constraint written into the method: R2. Fairness studied, not a task name: code Fairness."),
    ("SoK: Security and Privacy in TinyML Deployments",
     "A systematization of threats (model extraction, leakage) and defences for TinyML, with a taxonomy of mitigation strategies.",
     "R6", {"Security & robustness": "yes", "Privacy & data protection": "yes"},
     "A survey/systematization: R6 regardless of topic. Multi-label dimensions: both dimensions it substantively covers."),
]


def main():
    import csv

    rows = list(csv.DictReader(open(SAMPLE, encoding="utf-8-sig")))
    wb = Workbook()
    split = "--split" in sys.argv

    # ---------------------------------------------------------- Code sheet
    def build_code_sheet(ws, subset, start_n):
        ws.title = "Code"
        head = ["#", "EID", "Title", "Year", "Abstract", "role_2 (dropdown)"] + \
               [f"{d} (yes/no)" for d in DIMS] + ["notes"]
        ws.append(head)
        for c in ws[1]:
            c.font = Font(bold=True, color="FFFFFF")
            c.fill = PatternFill("solid", fgColor="44546A")
            c.alignment = Alignment(vertical="center", wrap_text=True)
        dv_role = DataValidation(type="list", formula1='"' + ",".join(ROLES) + '"',
                                 allow_blank=True, showErrorMessage=True)
        dv_role.error = "Pick R1-R6 from the dropdown"
        dv_role.errorTitle = "Invalid role"
        ws.add_data_validation(dv_role)
        dv_yn = DataValidation(type="list", formula1='"yes,no"', allow_blank=True,
                               showErrorMessage=True)
        dv_yn.error = "yes or no"
        dv_yn.errorTitle = "Invalid dimension code"
        ws.add_data_validation(dv_yn)
        for i, r in enumerate(subset):
            ws.append([start_n + i, r["EID"], r["Title"], r["Year"], r["Abstract"]])
            row = i + 2
            ws.cell(row=row, column=1).alignment = Alignment(horizontal="center")
            ws.cell(row=row, column=4).alignment = Alignment(horizontal="center")
            dv_role.add(ws.cell(row=row, column=6))
            for j in range(len(DIMS)):
                cell = ws.cell(row=row, column=7 + j)
                dv_yn.add(cell)
                cell.alignment = Alignment(horizontal="center")
            ws.row_dimensions[row].height = 64
        ws.column_dimensions["A"].width = 4
        ws.column_dimensions["B"].width = 24
        ws.column_dimensions["C"].width = 46
        ws.column_dimensions["D"].width = 7
        ws.column_dimensions["E"].width = 90
        ws.column_dimensions["F"].width = 17
        for j in range(len(DIMS)):
            ws.column_dimensions[get_column_letter(7 + j)].width = 13
        ws.column_dimensions[get_column_letter(7 + len(DIMS))].width = 28
        ws.freeze_panes = "F2"

    # -------------------------------------------------- Instructions sheet
    def build_instructions(wb):
        ins = wb.create_sheet("Instructions")
        ins.column_dimensions["A"].width = 110
        lines = [
            ("Second coding — instructions", True),
            ("", None),
            ("You are the second coder. Code each paper from the TITLE and ABSTRACT only, on the Code sheet:", False),
            ("  1. role_2: pick R1–R6 from the dropdown. One primary role per paper.", False),
            ("  2. The eight dimension columns: yes/no from the dropdown, multi-label (yes every dimension the paper substantively covers).", False),
            ("  3. notes: optional — where a paper is ambiguous, code it as you see it and note why. Ambiguity is a finding, not an error.", False),
            ("", None),
            ("Decision rule for the role: if you removed every mention of compression, would the ethical", False),
            ("contribution still stand? Yes → the paper uses compression for an ethical goal (R3) or compression", False),
            ("enables the outcome (R5). No → the paper measures compression's effect (R1), constrains it (R2),", False),
            ("attacks through it (R4), or surveys the field (R6).", False),
            ("", None),
            ("Code a dimension only when it is studied or engineered — not when it is a motivating adjective.", False),
            ("See the Definitions sheet for the per-dimension do/don't rules.", False),
            ("", None),
            ("Practical: ~45 seconds per row; this part is one of two, so about 45 minutes. The file autosaves;", False),
            ("you can stop and continue later. Do NOT open first-coder-key.csv before you finish: the", False),
            ("comparison must be blind.", False),
            ("", None),
            ("When done: save the file and send it back (both parts). verify-kappa.py --xlsx reads them", False),
            ("directly and reports Cohen's kappa for the role and the per-dimension agreement.", False),
        ]
        for i, (text, bold) in enumerate(lines):
            c = ins.cell(row=i + 1, column=1, value=text)
            if bold:
                c.font = Font(bold=True, size=13)

    # -------------------------------------------------- Definitions sheet
    def build_definitions(wb):
        dfn = wb.create_sheet("Definitions")
        dfn.column_dimensions["A"].width = 12
        dfn.column_dimensions["B"].width = 105
        dfn.append(["Role", "Definition"])
        for c in dfn[1]:
            c.font = Font(bold=True)
        for k in ROLES:
            dfn.append([k, ROLE_DEFS[k]])
        dfn.append([])
        dfn.append(["Dimension", "Code it when… / do NOT code when…"])
        hrow = len(ROLES) + 3
        for c in dfn.cell(row=hrow, column=1), dfn.cell(row=hrow, column=2):
            c.font = Font(bold=True)
        for d in DIMS:
            dfn.append([d, DIM_RULES[d]])

    # -------------------------------------------------- Worked examples
    def build_examples(wb):
        ex = wb.create_sheet("Worked examples")
        ex.column_dimensions["A"].width = 40
        ex.column_dimensions["B"].width = 70
        ex.column_dimensions["C"].width = 8
        ex.column_dimensions["D"].width = 60
        ex.append(["Title (abridged)", "Abstract (abridged)", "Coding", "Why"])
        for c in ex[1]:
            c.font = Font(bold=True)
        for title, abstract, role, dims, why in EXAMPLES:
            ex.append([title, abstract, role + " / " +
                       "; ".join(f"{k}=yes" for k in dims), why])

    # ---------------------------------------------------------- assemble
    single = len(rows) <= 60 or not split
    if single:
        build_code_sheet(wb.active, rows, 1)
        build_instructions(wb)
        build_definitions(wb)
        build_examples(wb)
        wb.save(OUT)
        print("wrote", OUT)
    else:
        halves = (rows[:58], rows[58:])
        for part, subset in ((1, halves[0]), (2, halves[1])):
            wbp = Workbook()
            build_code_sheet(wbp.active, subset, 1 + (0 if part == 1 else 58))
            build_instructions(wbp)
            build_definitions(wbp)
            build_examples(wbp)
            path = OUT.replace(".xlsx", f"-part{part}.xlsx")
            wbp.save(path)
            print("wrote", path, f"({len(subset)} rows)")



if __name__ == "__main__":
    main()
