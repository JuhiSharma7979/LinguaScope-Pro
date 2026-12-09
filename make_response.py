"""
Point-by-point response to the review comments.   python make_response.py
Writes paper/Response_to_Reviewers.docx.  Counts are read from the paper generator's own checks.
"""
import json
import os

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

BASE = os.path.dirname(os.path.abspath(__file__))
R = json.load(open(os.path.join(BASE, "outputs", "results.json"), encoding="utf-8"))

ROWS = [
    ("1", "Rewrite the abstract in 250-300 words: purpose of the study, then methods and novelty, then main "
          "results, then conclusions; keep it objective.",
     "The abstract was rewritten in that order (261 words). It opens with the purpose, states the novelty "
     "(large balanced dataset, compact linear SVM with a calibrated confidence gate, supervised code-switch models, "
     "offline translation memory), reports the measured results, and ends with the conclusion including the "
     "measures that stay below 94%.",
     "Abstract"),
    ("2", "Use 'Justify' alignment for paragraphs throughout the paper.",
     "All body paragraphs and bullet items are justified in the Word file; the LaTeX version is justified by "
     "default.",
     "Whole paper"),
    ("3", "Section 3 should be Problem Formulation: research gaps in the related work and how each is resolved.",
     "A new Section 3 defines the three tasks formally (Eqs. 1-3), lists six research gaps found in the related "
     "work, and states for each gap what was done in this work.",
     "Section 3"),
    ("4", "Section 4 should be Proposed Methodology with one pipeline diagram, followed by the subsections "
          "Dataset, Preprocessing, Feature extraction and Classification.",
     "Section 4 now opens with one diagram of the complete methodology (Fig. 1) and has exactly the four "
     "requested subsections 4.1-4.4. Code-switch classification and language conversion are described inside 4.4.",
     "Section 4, Fig. 1"),
    ("5", "Section 5 should be Results and Discussion: implementation (system specification, language, simulation) "
          "and evaluation metrics; then subsections with a few lines, a table and 2-3 lines after each table; the "
          "last table must compare the proposed method with a few existing works (Ref. No., method, result); then "
          "a one-paragraph summary; then the Conclusion.",
     "Section 5 begins with the implementation details (Xeon 2.10 GHz, one core, 3 GB RAM, Linux, Python 3.12, "
     "scikit-learn, FastText, TensorFlow CPU, fixed seed) and the evaluation metrics (Eqs. 10-13). Subsections "
     "5.1-5.6 each give a few lines, one table and a short discussion. Table 10 (Section 5.7) compares the "
     "proposed method with the works cited in Related Work and with langid.py, langdetect, Lingua, FastText and a "
     "Transformer measured on the same sentences. Section 5.8 is a single summary paragraph, followed by "
     "Section 6 Conclusion.",
     "Section 5, Table 10, Section 6"),
    ("6", "Add equation numbers to every equation.",
     "All 13 equations are numbered (1)-(13) in both the Word and LaTeX versions.",
     "Sections 3-5"),
    ("7", "There are 23 tables; reduce to a maximum of 10. Remove the tables from the limitations (Table 22) and "
          "future-work (Table 23) sections and write them as sentences.",
     "The paper now has 10 tables. Related tables were merged (for example, accuracy by text length and the "
     "confidence-gate results are one table). The limitations and future-work tables were removed and their content "
     "is written as sentences in Section 6; the 106-row per-language appendix was moved to the supplementary file "
     "outputs/tables/per_language_metrics_all.csv.",
     "Tables 1-10, Section 6"),
]

NOTE = ("Where a result in the paper is below the 94% goal it is still reported as measured: "
        f"{R['scorecard_summary']['pass']} of {R['scorecard_summary']['measures']} scored measures reach 94%. "
        "The published results in Table 10 are quoted as reported by the cited authors on their own data and are "
        "marked 'Same data: No'; the proposed method is claimed to be better only on the rows measured on identical "
        "sentences.")


def shade(cell, color):
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), color)
    tcPr.append(shd)


def main():
    doc = Document()
    s = doc.sections[0]
    s.left_margin = s.right_margin = Cm(2.0)
    st = doc.styles["Normal"]
    st.font.name, st.font.size = "Times New Roman", Pt(11)
    p = doc.add_paragraph()
    r = p.add_run("Response to Review Comments")
    r.bold, r.font.size = True, Pt(16)
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p = doc.add_paragraph()
    p.add_run("Paper: LinguaScope Pro: Large-Scale Language Identification, Code-Switch Analysis and Language "
              "Conversion for Everyday Multilingual Text").italic = True
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    doc.add_paragraph("Every comment was addressed. The table gives the comment, the action taken and the "
                      "place in the revised paper.").alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    t = doc.add_table(rows=1, cols=4)
    t.style = "Table Grid"
    for i, h in enumerate(("No.", "Review comment", "Action taken", "Where")):
        c = t.rows[0].cells[i]
        c.text = ""
        run = c.paragraphs[0].add_run(h)
        run.bold = True
        run.font.color.rgb = RGBColor(255, 255, 255)
        shade(c, "1F3A5F")
    for row in ROWS:
        cells = t.add_row().cells
        for i, v in enumerate(row):
            cells[i].text = ""
            para = cells[i].paragraphs[0]
            para.add_run(v).font.size = Pt(9.5)
            if i in (1, 2):
                para.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for row in t.rows:
        for i, w in enumerate((1.0, 5.6, 8.0, 2.8)):
            row.cells[i].width = Cm(w)
    doc.add_paragraph()
    doc.add_paragraph(NOTE).alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    path = os.path.join(BASE, "paper", "Response_to_Reviewers.docx")
    doc.save(path)
    print("saved", path)


if __name__ == "__main__":
    main()
