"""Build data/programs.csv: 20 real graduate programs (5 countries x 4 fields).

Every number carries its source link. Tuition comes from the university's own page where one
was found ("official"); otherwise from a named listing site ("third-party"), so it can be
checked and replaced. Living costs are each country's official student-visa living-cost
requirement (US: the university's own cost-of-attendance budget). Amounts are converted to USD
with the exchange rates below.

    python -m data.build_programs

Columns used by the recommender: program_id, university, program, country, field, ranking,
min_gpa, tuition_usd, living_cost_usd, description. `ranking` and `min_gpa` are left empty:
no reliable per-program source was found, and guessing would make the data look more
precise than it is.
"""
from __future__ import annotations

import csv
from pathlib import Path

OUT = Path(__file__).resolve().parent / "programs.csv"
AS_OF = "2026-12-03"

FX = {"USD": 1.0, "CAD": 0.7331, "GBP": 1.3483, "EUR": 1.1818, "AUD": 0.7118}  # USD per 1 unit
FX_SOURCE = "https://ca.finance.yahoo.com/markets/currencies/ (retrieved 2026-12-03)"

# Official student-visa living-cost requirements, per year, local currency
LIVING = {
    "Canada": (23448, "CAD", "IRCC study permit proof of funds, single applicant, from 2026-09-01",
               "https://www.cicnews.com/2026/08/canada-hikes-funds-needed-by-study-permit-applicants-0879805.html"),
    "UK-London": (1529 * 9, "GBP", "UK Student visa maintenance in London: GBP 1,529 x 9 months",
                  "https://www.gov.uk/student-visa/money"),
    "UK-Outside": (1171 * 9, "GBP", "UK Student visa maintenance outside London: GBP 1,171 x 9 months",
                   "https://www.gov.uk/student-visa/money"),
    "Germany": (11904, "EUR", "German blocked account for student visas: EUR 992 x 12 months",
                "https://www.auswaertiges-amt.de/en/sperrkonto/388600"),
    "Australia": (29710, "AUD", "Australian Student visa (subclass 500) living-cost requirement, 12 months",
                  "https://international.cit.edu.au/study/canberra/living_costs"),
}

P = [
    dict(program_id="US-STAN-MSCS", university="Stanford University", program="MS in Computer Science",
         country="USA", field="Computer Science", city="Stanford, CA", tuition=23239 * 3, currency="USD",
         gpa_typical=3.7, toefl_min=90, ielts_min=7,
         requirements_source="https://gradadmissions.stanford.edu/apply/test-scores",
         note="Graduate School of Engineering, 11-18 units: USD 23,239 per quarter x 3 quarters (2026-27)",
         source="https://studentservices.stanford.edu/tuition-rates/2026-2027-graduate-and-professional-tuition-rates",
         source_type="official",
         url="https://studentservices.stanford.edu/tuition-rates/2026-2027-graduate-and-professional-tuition-rates",
         living=(61142, "USD", "Stanford standard 12-month on-campus non-tuition budget, 2026-27",
                 "https://ed.stanford.edu/admissions/financing/masters"),
         description="algorithms artificial intelligence machine learning systems software engineering theory"),
    dict(program_id="US-MIT-MBAN", university="Massachusetts Institute of Technology (MIT Sloan)",
         program="Master of Business Analytics", country="USA", field="Data Science", city="Cambridge, MA",
         tuition=96884, currency="USD", note="MIT Sloan MBAn tuition, 2026-27 (12-month program)",
         source="https://mitsloan.mit.edu/master-of-business-analytics/tuition-and-financial-aid",
         source_type="official",
         url="https://mitsloan.mit.edu/master-of-business-analytics/tuition-and-financial-aid",
         living=(144315 - 89775, "USD", "MIT graduate cost of attendance 2026-27: 12-month budget minus tuition",
                 "https://sfs.mit.edu/graduate-financial-aid"),
         description="data science analytics machine learning optimization statistics business decisions"),
    dict(program_id="US-CMU-MSIS", university="Carnegie Mellon University", program="MS in Information Security",
         country="USA", field="Cybersecurity", city="Pittsburgh, PA", tuition=61510, currency="USD",
         note="INI MSIS tuition: USD 30,755 per semester x 2 (2026-27)",
         source="https://www.cmu.edu/ini/admissions/financial/tuition.html", source_type="official",
         url="https://www.cmu.edu/ini/academics/msis/",
         living=(32590, "USD", "CMU INI estimated living expenses (table labelled AY 2025-26)",
                 "https://www.cmu.edu/ini/admissions/financial/tuition.html"),
         description="information security network security systems engineering risk management privacy cryptography"),
    dict(program_id="US-MIT-MBA", university="Massachusetts Institute of Technology (MIT Sloan)", program="MBA",
         country="USA", field="Business", city="Cambridge, MA", tuition=91892, currency="USD",
         note="MIT Sloan MBA tuition 2026-27, including the USD 2,200 program fee",
         source="https://mitsloan.mit.edu/mba/admissions/financing-your-education", source_type="official",
         url="https://mitsloan.mit.edu/mba/admissions/financing-your-education",
         living=(109017 - 66720, "USD", "MIT graduate cost of attendance 2026-27: 9-month budget minus tuition",
                 "https://sfs.mit.edu/graduate-financial-aid"),
         description="management strategy finance entrepreneurship innovation leadership"),
    dict(program_id="CA-UOFT-MSCAC", university="University of Toronto", program="MSc in Applied Computing",
         country="Canada", field="Computer Science", city="Toronto, ON", tuition=56000, currency="CAD",
         note="International tuition per year as listed by TopUniversities",
         source="https://www.topuniversities.com/node/3159719", source_type="third-party",
         url="https://mscac.utoronto.ca/faq", living="Canada",
         description="applied computing artificial intelligence machine learning software systems industry internship"),
    dict(program_id="CA-UBC-MDS", university="University of British Columbia", program="Master of Data Science",
         country="Canada", field="Data Science", city="Vancouver, BC", tuition=57469, currency="CAD",
         note="International tuition per year as listed by Collegedunia (10-month program)",
         source="https://collegedunia.com/canada/college/64-the-university-of-british-columbia-vancouver/masters-data-science-4598",
         source_type="third-party", url="https://masterdatascience.ubc.ca/admissions/tuition-and-financial-aid",
         living="Canada",
         description="data science statistics machine learning data wrangling visualization computing"),
    dict(program_id="CA-CONC-MENGISS", university="Concordia University",
         program="Master of Engineering in Information Systems Security", country="Canada", field="Cybersecurity",
         city="Montreal, QC", tuition=24088, currency="CAD",
         note="International tuition per year as listed by TopUniversities",
         source="https://www.topuniversities.com/node/3173423", source_type="third-party",
         url="https://www.topuniversities.com/node/3173423", living="Canada",
         description="information systems security malware network security cryptographic protocols database security privacy"),
    dict(program_id="CA-UOFT-MBA", university="University of Toronto (Rotman)", program="MBA", country="Canada",
         field="Business", city="Toronto, ON", tuition=139140 / 2, currency="CAD",
         note="International program tuition CAD 139,140 (find-mba listing) spread over 2 years",
         source="https://find-mba.com/schools/americas/canada/toronto-rotman/programs", source_type="third-party",
         url="https://www.sgs.utoronto.ca/?p=19847", living="Canada",
         description="management strategy finance leadership consulting analytics"),
    dict(program_id="UK-IMP-MSCCOMP", university="Imperial College London", program="MSc Computing", country="UK",
         field="Computer Science", city="London", tuition=46000, currency="GBP",
         note="Overseas fee, 2026 entry (1-year MSc)",
         source="https://www.imperial.ac.uk/study/courses/postgraduate-taught/2026/computing/", source_type="official",
         url="https://www.imperial.ac.uk/study/courses/postgraduate-taught/2026/computing/", living="UK-London",
         description="computing software engineering programming algorithms artificial intelligence systems"),
    dict(program_id="UK-UCL-MSCDS", university="University College London", program="MSc Data Science", country="UK",
         field="Data Science", city="London", tuition=46700, currency="GBP",
         note="Overseas tuition 2026/27 (1-year MSc)",
         source="https://www.ucl.ac.uk/prospective-students/graduate/taught-degrees/data-science-msc-2026",
         source_type="official",
         url="https://www.ucl.ac.uk/prospective-students/graduate/taught-degrees/data-science-msc-2026",
         living="UK-London",
         description="data science statistics computational methods machine learning statistical computing"),
    dict(program_id="UK-RHUL-MSCICS", university="Royal Holloway, University of London",
         program="MSc Information and Cyber Security", country="UK", field="Cybersecurity", city="Egham, Surrey",
         tuition=29300, currency="GBP", note="International/EU fee shown on the course page (1-year MSc)",
         source="https://www.royalholloway.ac.uk/studying-here/postgraduate/information-security/information-and-cyber-security",
         source_type="official",
         url="https://www.royalholloway.ac.uk/studying-here/postgraduate/information-security/information-and-cyber-security",
         living="UK-Outside",
         description="information security cyber security cryptography network security risk management"),
    dict(program_id="UK-WBS-MSCMGT", university="University of Warwick (Warwick Business School)",
         program="MSc Management", country="UK", field="Business", city="Coventry", tuition=38570, currency="GBP",
         note="EU/International fee (1-year MSc)", source="https://www.wbs.ac.uk/courses/postgraduate/management/fees/",
         source_type="official", url="https://www.wbs.ac.uk/courses/postgraduate/management/fees/", living="UK-Outside",
         description="management strategy marketing finance operations organisational behaviour"),
    dict(program_id="DE-TUM-MSCINF", university="Technical University of Munich", program="MSc Informatics",
         country="Germany", field="Computer Science", city="Munich", tuition=12000, currency="EUR",
         note="Non-EU tuition: EUR 6,000 per semester x 2 (semester fee extra)",
         source="https://tum.de/en/studies/degree-programs/detail/informatics-master-of-science-msc",
         source_type="official", url="https://tum.de/en/studies/degree-programs/detail/informatics-master-of-science-msc",
         living="Germany", description="informatics algorithms software engineering machine learning systems theory"),
    dict(program_id="DE-LMU-MSCDS", university="Ludwig Maximilian University of Munich", program="MSc Data Science",
         country="Germany", field="Data Science", city="Munich", tuition=0, currency="EUR",
         note="No tuition fee, per the Expatrio program database (semester fee extra)",
         source="https://www.expatrio.com/studybuddy/programdatabase/search/university-of-the-saarland-cyber-security-104916125661?hsLang=en",
         source_type="third-party", url="", living="Germany",
         description="data science statistics machine learning computer science data analysis"),
    dict(program_id="DE-UDS-MSCCYS", university="Saarland University", program="MSc Cybersecurity", country="Germany",
         field="Cybersecurity", city="Saarbrucken", tuition=0, currency="EUR",
         note="Tuition fees: none (semester fee extra)",
         source="https://www.uni-saarland.de/en/study/programmes/master/cybersecurity.html", source_type="official",
         url="https://www.uni-saarland.de/en/study/programmes/master/cybersecurity.html", living="Germany",
         description="cybersecurity cryptography systems security privacy research"),
    dict(program_id="DE-UMA-MMM", university="University of Mannheim", program="Mannheim Master in Management",
         country="Germany", field="Business", city="Mannheim", tuition=3000, currency="EUR",
         note="Non-EU tuition: EUR 1,500 per semester x 2 (semester fee extra)",
         source="https://www.uni-mannheim.de/en/academics/before-your-studies/programs/mannheim-master-in-management/",
         source_type="official",
         url="https://www.uni-mannheim.de/en/academics/before-your-studies/programs/mannheim-master-in-management/",
         living="Germany",
         description="management accounting finance marketing information systems flexible curriculum"),
    dict(program_id="AU-UOM-MCS", university="University of Melbourne", program="Master of Computer Science",
         country="Australia", field="Computer Science", city="Melbourne", tuition=68480, currency="AUD",
         note="International fee per year (2027), as listed by xuanxiao.org citing the university",
         source="https://xuanxiao.org/en/programmes/01m5ehn1sppxg3v9g934qqewz8", source_type="third-party",
         url="https://study.unimelb.edu.au/find/courses/graduate/master-of-computer-science/fees/", living="Australia",
         description="computer science artificial intelligence distributed computing software algorithms research"),
    dict(program_id="AU-UNSW-MDSD", university="UNSW Sydney", program="Master of Data Science and Decisions",
         country="Australia", field="Data Science", city="Sydney", tuition=62000, currency="AUD",
         note="2026 indicative first-year full fee, as listed by Educatly",
         source="https://www.educatly.com/program/527773/master-of-data-science-and-decisions",
         source_type="third-party", url="https://www.unsw.edu.au/study/postgraduate/master-of-data-science-and-decisions",
         living="Australia", description="data science statistics machine learning modelling analysis decisions"),
    dict(program_id="AU-MON-MCYB", university="Monash University", program="Master of Cybersecurity",
         country="Australia", field="Cybersecurity", city="Melbourne", tuition=60040, currency="AUD",
         note="International fee per 48 credit points (2027)",
         source="https://www.monash.edu/study/courses/find-a-course/cybersecurity-c6002?international=true",
         source_type="official",
         url="https://www.monash.edu/study/courses/find-a-course/cybersecurity-c6002?international=true",
         living="Australia", description="cybersecurity blockchain network security systems security digital forensics"),
    dict(program_id="AU-USYD-MCOM", university="University of Sydney", program="Master of Commerce",
         country="Australia", field="Business", city="Sydney", tuition=61700, currency="AUD",
         note="International tuition per year as listed by TopUniversities (18-month program)",
         source="https://www.topuniversities.com/universities/university-sydney/postgrad/master-commerce",
         source_type="third-party",
         url="https://www.topuniversities.com/universities/university-sydney/postgrad/master-commerce",
         living="Australia", description="commerce finance marketing business analytics management accounting"),
]


def build() -> list[dict]:
    rows = []
    for p in P:
        liv = p["living"]
        amount, lcur, lnote, lsrc = LIVING[liv] if isinstance(liv, str) else liv
        rows.append({
            "program_id": p["program_id"], "university": p["university"], "program": p["program"],
            "country": p["country"], "field": p["field"], "ranking": p.get("ranking"), "min_gpa": p.get("min_gpa"),
"gpa_typical": p.get("gpa_typical"),
"toefl_min": p.get("toefl_min"), "ielts_min": p.get("ielts_min"),
"requirements_source": p.get("requirements_source"),
            "tuition_usd": round(p["tuition"] * FX[p["currency"]]),
            "living_cost_usd": round(amount * FX[lcur]),
            "description": p["description"], "city": p["city"], "url": p["url"],
            "currency": p["currency"], "tuition_local": round(p["tuition"]), "living_local": round(amount),
            "living_currency": lcur, "tuition_note": p["note"], "tuition_source": p["source"],
            "tuition_source_type": p["source_type"], "living_note": lnote, "living_source": lsrc,
            "fx_usd_per_unit": FX[p["currency"]], "fx_source": FX_SOURCE, "data_as_of": AS_OF,
        })
    return rows


def main() -> None:
    rows = build()
    with open(OUT, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0]))
        w.writeheader()
        w.writerows(rows)
    official = sum(r["tuition_source_type"] == "official" for r in rows)
    print(f"Wrote {len(rows)} programs to {OUT} ({official} with official tuition sources)")


if __name__ == "__main__":
    main()
