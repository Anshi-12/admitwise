import random
import pandas as pd
from pathlib import Path

random.seed(42)

output = Path(__file__).resolve().parent
root = output.parents[1]
source = root / "data" / "programs.csv"

if not source.is_file():
    raise FileNotFoundError(
        f"Real university dataset not found: {source}"
    )

df = pd.read_csv(source, dtype={"program_id": str})

required = [
    "program_id", "university", "program",
    "country", "field", "ranking", "min_gpa",
    "tuition_usd", "living_cost_usd", "description"
]

missing = set(required) - set(df.columns)

if missing:
    raise ValueError(f"Missing columns: {missing}")

if df.empty:
    raise ValueError("Program dataset is empty.")

if df["program_id"].isna().any() or df["program_id"].duplicated().any():
    raise ValueError("Missing or duplicate program IDs.")

if df["program_id"].str.startswith("MOCK").any():
    raise ValueError("Dataset still contains mock programs.")

programs = df.to_dict("records")

fields = df["field"].dropna().unique().tolist()
countries = df["country"].dropna().unique().tolist()

students = []

for i in range(300):
    field = random.choice(fields)

    students.append({
        "student_id": f"S{i+1:04d}",
        "gpa": round(random.uniform(2.5, 4.0), 2),
        "gre": random.randint(290, 340),
        "toefl": random.randint(80, 120),
        "budget_usd": random.randint(20000, 80000),
        "field": field,
        "interests": field,
        "country": random.choice(countries)
    })

admissions = []

for student in students:
    for program in random.sample(
        programs, min(10, len(programs))
    ):

        min_gpa = pd.to_numeric(
            program["min_gpa"], errors="coerce"
        )

        if pd.isna(min_gpa):
            min_gpa = 3.0

        probability = 0.45

        if student["gpa"] >= min_gpa:
            probability += 0.25
        else:
            probability -= 0.25

        if student["field"] == program["field"]:
            probability += 0.15

        admissions.append({
            "student_id": student["student_id"],
            "program_id": program["program_id"],
            "admitted": int(random.random() < probability)
        })

df.to_csv(output / "programs.csv", index=False)

pd.DataFrame(students).to_csv(
    output / "students.csv", index=False
)

pd.DataFrame(admissions).to_csv(
    output / "admissions.csv", index=False
)

print("Dataset generation successful!")
print(f"Real programs: {len(programs)}")
print(f"Synthetic students: {len(students)}")
print(f"Synthetic admissions: {len(admissions)}")
