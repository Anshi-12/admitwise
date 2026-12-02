import random
import pandas as pd
from pathlib import Path

random.seed(42)
output = Path(__file__).resolve().parent

countries = ["USA", "Canada", "UK", "Germany", "Australia"]

fields = {
    "Computer Science": "AI machine learning algorithms software",
    "Data Science": "statistics analytics deep learning data mining",
    "Business": "finance management marketing economics",
    "Engineering": "robotics automation systems design",
    "Cybersecurity": "network security cryptography privacy"
}

programs = []

for i in range(50):
    field = list(fields)[i % len(fields)]
    country = countries[(i // 5) % len(countries)]

    programs.append({
        "program_id": f"MOCK_P{i+1:03d}",
        "university": f"Sample University {i+1}",
        "program": f"MS in {field}",
        "country": country,
        "field": field,
        "ranking": random.randint(1, 500),
        "min_gpa": round(random.uniform(2.5, 3.7), 2),
        "tuition_usd": random.randint(10000, 50000),
        "living_cost_usd": random.randint(8000, 20000),
        "description": fields[field]
    })

students = []

for i in range(300):
    field = random.choice(list(fields))

    students.append({
        "student_id": f"S{i+1:04d}",
        "gpa": round(random.uniform(2.5, 4.0), 2),
        "gre": random.randint(290, 340),
        "toefl": random.randint(80, 120),
        "budget_usd": random.randint(20000, 80000),
        "field": field,
        "interests": fields[field],
        "country": random.choice(countries)
    })

admissions = []

for student in students:
    for program in random.sample(programs, 10):

        probability = 0.45

        if student["gpa"] >= program["min_gpa"]:
            probability += 0.25
        else:
            probability -= 0.25

        if student["field"] == program["field"]:
            probability += 0.15

        admitted = int(random.random() < probability)

        admissions.append({
            "student_id": student["student_id"],
            "program_id": program["program_id"],
            "admitted": admitted
        })

pd.DataFrame(programs).to_csv(
    output / "programs.csv", index=False
)

pd.DataFrame(students).to_csv(
    output / "students.csv", index=False
)

pd.DataFrame(admissions).to_csv(
    output / "admissions.csv", index=False
)

print("Dataset generation successful!")
print(f"Programs: {len(programs)}")
print(f"Students: {len(students)}")
print(f"Admission records: {len(admissions)}")
