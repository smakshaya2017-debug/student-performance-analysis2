# ==========================================================
# WEEK 1: STUDENT PERFORMANCE DATA ANALYSIS
# Tools: Python, NumPy, Pandas, Matplotlib
# ==========================================================
from pathlib import Path
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

# ---------- 1. LOAD THE CSV ----------
import zipfile

ZIP_FILE = "archive (9).zip"
CSV_NAME = "Students Performance Dataset.csv"   # the main file inside the zip

if Path(ZIP_FILE).exists():
    with zipfile.ZipFile(ZIP_FILE) as z:
        names = [n for n in z.namelist() if n.lower().endswith(".csv")]
        print("CSV files inside the zip:", names)
        if CSV_NAME not in names:
            good = [n for n in names if "biased" not in n.lower()]
            CSV_NAME = (good or names)[0]
        with z.open(CSV_NAME) as f:
            df = pd.read_csv(f)
    path = Path(CSV_NAME)
else:
    csvs = [p for p in Path(".").glob("*.csv") if p.name != "student_results.csv"]
    if not csvs:
        raise FileNotFoundError("Upload your Kaggle zip or CSV to Colab first.")
    path = csvs[0]
    df = pd.read_csv(path)

df.columns = df.columns.str.strip()
print(f"File: {path.name}")
print(f"Loaded shape: {df.shape}")
print("\nColumns:", df.columns.tolist())
print("\nFirst 5 rows:")
print(df.head())

# ---------- 2. PICK THE SCORE COLUMNS ----------
lower = {c.lower(): c for c in df.columns}

def pick(names):
    return [lower[n] for n in names if n in lower]

subjects = pick(["math score", "reading score", "writing score"])
if not subjects:
    subjects = pick(["midterm_score", "final_score", "assignments_avg",
                     "quizzes_avg", "participation_score", "projects_score"])
if not subjects:
    subjects = [c for c in df.select_dtypes("number").columns
                if any(k in c.lower() for k in ["score", "marks", "mark"])
                and "total" not in c.lower()]
if not subjects:
    raise ValueError("No score columns found. Set `subjects = [...]` manually.")

def short(c):
    return c.replace(" score", "").replace("_Score", "").replace("_Avg", "").replace("_", " ").title()

df = df.rename(columns={c: short(c) for c in subjects})
subjects = [short(c) for c in subjects]

for c in subjects:
    df[c] = pd.to_numeric(df[c], errors="coerce")
    if df[c].max() <= 10:
        df[c] = df[c] * 10
        print(f"Note: '{c}' was out of 10, rescaled to 0-100")
print("\nScore columns used:", subjects)

def find_col(keyword):
    for c in df.columns:
        if keyword in c.lower() and c not in subjects:
            return c
    return None

attendance_col = find_col("attendance")
study_col = find_col("study")
sleep_col = find_col("sleep")
stress_col = find_col("stress")
group_col = next((c for c in df.columns
                  if c.lower() in ["gender", "department", "test preparation course"]), None)

# ---------- 3. MISSING VALUES ----------
print("\n=== MISSING VALUES BEFORE CLEANING ===")
missing_before = df.isna().sum()
print(missing_before[missing_before > 0] if missing_before.sum() else "No missing values found")

df_clean = df.copy().drop_duplicates()

for col in subjects:
    df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
    df_clean[col] = df_clean[col].fillna(float(np.nanmedian(df_clean[col].to_numpy(dtype=float))))

for col in [attendance_col, study_col, sleep_col, stress_col]:
    if col is not None and df_clean[col].isna().any():
        df_clean[col] = pd.to_numeric(df_clean[col], errors="coerce")
        df_clean[col] = df_clean[col].fillna(df_clean[col].median())

print("\n=== MISSING VALUES AFTER CLEANING (score columns) ===")
print(int(df_clean[subjects].isna().sum().sum()), "missing")

# ---------- 4. AVERAGES, GRADES, PASS/FAIL ----------
scores = df_clean[subjects].to_numpy(dtype=float)
df_clean["Average"] = np.round(np.mean(scores, axis=1), 2)

def get_grade(avg):
    if avg >= 85: return "A+"
    if avg >= 75: return "A"
    if avg >= 65: return "B+"
    if avg >= 50: return "C"
    return "RA"

df_clean["Grade"] = df_clean["Average"].apply(get_grade)

PASS_CUTOFF = 50.0
core = [c for c in subjects if c != "Participation"]
passed_all = (df_clean[core] >= PASS_CUTOFF).all(axis=1)
df_clean["Result"] = np.where((df_clean["Average"] >= PASS_CUTOFF) & passed_all, "Pass", "Fail")

# ---------- 5. PERFORMANCE INSIGHTS ----------
subject_means = pd.Series(np.mean(scores, axis=0), index=subjects)
strongest, weakest = subject_means.idxmax(), subject_means.idxmin()
class_avg = float(np.mean(df_clean["Average"].to_numpy()))
class_median = float(np.median(df_clean["Average"].to_numpy()))
pass_rate = float((df_clean["Result"] == "Pass").mean() * 100)
fail_counts = {c: int((df_clean[c] < PASS_CUTOFF).sum()) for c in subjects}
most_fail = max(fail_counts, key=fail_counts.get)

id_col = next((c for c in df_clean.columns if c.lower() in ["student_id", "studentid", "id"]), None)
if id_col is None:
    id_col = "StudentID"
    df_clean.insert(0, id_col, np.arange(1, len(df_clean) + 1))
top5 = df_clean.sort_values("Average", ascending=False).head(5)[[id_col, "Average", "Grade"]]

print("\n=== KEY FINDINGS ===")
print(f"1. Students analysed: {len(df_clean)}")
print(f"2. Class average: {class_avg:.2f} (median {class_median:.2f})")
print(f"3. Strongest area: {strongest} ({subject_means[strongest]:.2f})")
print(f"4. Weakest area: {weakest} ({subject_means[weakest]:.2f})")
print(f"5. Pass percentage: {pass_rate:.1f}%")
print(f"6. Most failures: {most_fail} ({fail_counts[most_fail]} students below {PASS_CUTOFF:.0f})")

findings_extra = []
factor_cols = [c for c in [attendance_col, study_col, sleep_col, stress_col] if c is not None]
corr_results = {}
for c in factor_cols:
    r = float(np.corrcoef(df_clean[c].to_numpy(dtype=float), df_clean["Average"].to_numpy())[0, 1])
    corr_results[c] = r
    strength = "no meaningful relationship" if abs(r) < 0.1 else ("a weak relationship" if abs(r) < 0.3 else "a clear relationship")
    findings_extra.append(f"{c} vs average marks: r = {r:.2f} ({strength})")
for line in findings_extra:
    print("-", line)

print("\n=== SUBJECT AVERAGES ===")
print(subject_means.round(2).to_string())

order = ["A+", "A", "B+", "C", "RA"]
grade_counts = df_clean["Grade"].value_counts().reindex(order, fill_value=0)
print("\n=== GRADE DISTRIBUTION ===")
print(grade_counts.to_string())
print("\n=== TOP 5 STUDENTS ===")
print(top5.to_string(index=False))

if group_col is not None:
    grp = df_clean.groupby(group_col).agg(
        students=("Average", "count"),
        avg_marks=("Average", "mean"),
        pass_rate_pct=("Result", lambda s: (s == "Pass").mean() * 100),
    ).round(2)
    print(f"\n=== AVERAGE MARKS BY {group_col.upper()} ===")
    print(grp)

# ---------- 6. CHARTS ----------
pf = df_clean["Result"].value_counts()
fig, axes = plt.subplots(2, 2, figsize=(13.5, 9.5))

ax1 = axes[0, 0]
b1 = ax1.bar(subject_means.index, subject_means.values, color="#2563eb")
ax1.axhline(PASS_CUTOFF, color="#64748b", linestyle=":", linewidth=1.5, label=f"Cutoff ({PASS_CUTOFF:.0f})")
ax1.set_title("Average Marks by Subject"); ax1.set_ylabel("Mean Score"); ax1.set_ylim(0, 115)
ax1.bar_label(b1, fmt="%.1f", padding=3); ax1.legend(loc="upper right")
plt.setp(ax1.get_xticklabels(), rotation=20, ha="right")

ax2 = axes[0, 1]
b2 = ax2.bar(grade_counts.index, grade_counts.values, color="#0ea5e9")
ax2.set_title("Grade Distribution"); ax2.set_xlabel("Grade"); ax2.set_ylabel("Number of Students")
ax2.bar_label(b2, padding=3)

ax3 = axes[1, 0]
ax3.pie(pf.values, labels=pf.index, autopct="%.0f%%", startangle=90,
        colors=["#0284c7" if l == "Pass" else "#f97316" for l in pf.index])
ax3.set_title("Pass vs Fail")

ax4 = axes[1, 1]
if factor_cols:
    fc = attendance_col or factor_cols[0]
    x = df_clean[fc].to_numpy(dtype=float); y = df_clean["Average"].to_numpy()
    ax4.scatter(x, y, alpha=0.5, color="#0284c7", s=18, label="Students")
    slope, intercept = np.polyfit(x, y, 1)
    xl = np.linspace(x.min(), x.max(), 100)
    ax4.plot(xl, slope * xl + intercept, "--", color="#dc2626", linewidth=2,
             label=f"Trend (r = {corr_results[fc]:.2f})")
    ax4.set_title(f"{fc} vs Average Marks"); ax4.set_xlabel(fc); ax4.set_ylabel("Average Marks"); ax4.legend()
else:
    ax4.hist(df_clean["Average"], bins=20, color="#0284c7", edgecolor="white")
    ax4.set_title("Distribution of Average Marks"); ax4.set_xlabel("Average Marks"); ax4.set_ylabel("Students")

plt.tight_layout()
plt.savefig("performance_charts.png", dpi=200, bbox_inches="tight")
plt.show()

# ---------- 7. EXPORT RESULTS AND README ----------
df_clean.to_csv("student_results.csv", index=False)

extra_md = "\n".join(f"- {l}" for l in findings_extra)
core_txt = ", ".join(core)
readme = f"""# Student Performance Data Analysis (Week 1)

Codomax Internship - Week 1 project. Analysis of student academic performance using **Python, NumPy, Pandas and Matplotlib**.

## Objective
Load a student dataset from CSV, handle missing values, calculate averages and grades, draw basic charts and summarise the findings.

## Dataset
- Source: Kaggle - Student Performance dataset (`{path.name}`)
- Students analysed: **{len(df_clean)}**
- Score columns used: {", ".join(subjects)} (participation was out of 10 and rescaled to 0-100)

## Tools
Python, NumPy, Pandas, Matplotlib, Google Colab

## Method
1. Loaded the CSV with Pandas and inspected its shape and columns.
2. Counted missing values, removed duplicates and filled missing numeric values with the median.
3. Used NumPy to calculate each student's average across the score columns.
4. Assigned grades: A+ >= 85, A >= 75, B+ >= 65, C >= 50, RA < 50.
5. Pass rule: average >= {PASS_CUTOFF:.0f} and each core score ({core_txt}) >= {PASS_CUTOFF:.0f}.
6. Calculated subject averages, pass rate and correlations, and drew four charts.

## Key Findings
- **Students analysed:** {len(df_clean)}
- **Class average:** {class_avg:.2f} (median {class_median:.2f})
- **Strongest area:** {strongest} ({subject_means[strongest]:.2f})
- **Weakest area:** {weakest} ({subject_means[weakest]:.2f})
- **Pass percentage:** {pass_rate:.1f}%
- **Most failures:** {most_fail} ({fail_counts[most_fail]} students below {PASS_CUTOFF:.0f})
{extra_md}

## Charts
![Student Performance Charts](performance_charts.png)

## How to run
1. Download the dataset from Kaggle and upload it to Google Colab.
2. Run the notebook from top to bottom.
3. Outputs: `student_results.csv`, `performance_charts.png`, `README.md`.

## Files
- `Week1_Student_Performance.ipynb` - notebook with code and outputs
- `student_results.csv` - averages, grades and pass/fail for every student
- `performance_charts.png` - four charts

## Limitations
- Correlation does not prove cause.
- Results describe this dataset only.
- Pass and grade rules are my own choices, not an official grading scheme.
"""
Path("README.md").write_text(readme, encoding="utf-8")
print("\nSaved: student_results.csv, performance_charts.png, README.md")
