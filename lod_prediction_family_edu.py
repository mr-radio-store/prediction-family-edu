import random
import numpy as np
import matplotlib.pyplot as plt

from rdflib import Graph, Namespace, Literal
from rdflib.namespace import XSD
from sklearn.linear_model import LogisticRegression

# ----------------------------------------
# 1. Create RDF Graph
# ----------------------------------------

EX = Namespace("http://example.org/eduCambodia#")
g = Graph()

EDU_LEVELS = ["Primary", "Secondary", "Tertiary"]
PROVINCES = ["Phnom_Penh", "Battambang", "Siem_Reap", "Kampong_Cham", "Takeo"]

NUM_STUDENTS = 1000
students_data = []

for i in range(NUM_STUDENTS):
    sid = f"student_{i}"
    s_uri = EX[sid]

    # ---- Family Background Variables ----
    parentEdu = random.choice(EDU_LEVELS)
    income = max(500, random.gauss(4500, 1800))  # household income
    school_quality = random.randint(1, 5)
    family_size = random.randint(3, 8)
    neighborhood_index = random.uniform(0, 1)  # 0=poor area, 1=developed
    urban = random.choice([0, 1])  # 1=urban, 0=rural
    internet_access = random.choice([0, 1])

    # ---- External Noise Factors ----
    financial_crisis = random.choice([0, 1]) if random.random() < 0.15 else 0
    pandemic_effect = random.choice([0, 1]) if random.random() < 0.20 else 0
    social_instability = random.gauss(0, 0.1)

    # ---- Synthetic Education Success Score ----
    score = (
        EDU_LEVELS.index(parentEdu) * 0.5 +
        (income / 8000) * 0.6 +
        school_quality * 0.4 +
        neighborhood_index * 0.5 +
        urban * 0.3 +
        internet_access * 0.5 -
        family_size * 0.1 -
        financial_crisis * 0.4 -
        pandemic_effect * 0.5 +
        social_instability
    )

    success = 1 if score > 2.5 else 0

    # ---- Store in RDF ----
    g.add((s_uri, EX.hasParentEducationLevel, Literal(parentEdu)))
    g.add((s_uri, EX.hasHouseholdIncome, Literal(round(income,2), datatype=XSD.float)))
    g.add((s_uri, EX.hasSchoolQualityIndex, Literal(school_quality, datatype=XSD.integer)))
    g.add((s_uri, EX.hasFamilySize, Literal(family_size, datatype=XSD.integer)))
    g.add((s_uri, EX.hasNeighborhoodIndex, Literal(neighborhood_index, datatype=XSD.float)))
    g.add((s_uri, EX.isUrban, Literal(urban, datatype=XSD.integer)))
    g.add((s_uri, EX.hasInternetAccess, Literal(internet_access, datatype=XSD.integer)))
    g.add((s_uri, EX.hasEducationOutcome, Literal(success, datatype=XSD.integer)))

print(f"Created {NUM_STUDENTS} RDF student records")

# ----------------------------------------
# 2. SPARQL Query
# ----------------------------------------

query = """
PREFIX ex: <http://example.org/eduCambodia#>
SELECT ?parentEdu ?income ?school ?family ?neigh ?urban ?internet ?success
WHERE {
    ?s ex:hasParentEducationLevel ?parentEdu .
    ?s ex:hasHouseholdIncome ?income .
    ?s ex:hasSchoolQualityIndex ?school .
    ?s ex:hasFamilySize ?family .
    ?s ex:hasNeighborhoodIndex ?neigh .
    ?s ex:isUrban ?urban .
    ?s ex:hasInternetAccess ?internet .
    ?s ex:hasEducationOutcome ?success .
}
"""

X = []
y = []

for row in g.query(query):
    parent_idx = EDU_LEVELS.index(str(row.parentEdu))
    X.append([
        parent_idx,
        float(row.income),
        int(row.school),
        int(row.family),
        float(row.neigh),
        int(row.urban),
        int(row.internet)
    ])
    y.append(int(row.success))

X = np.array(X)
y = np.array(y)

print("Feature matrix:", X.shape)

# ----------------------------------------
# 3. Logistic Regression Model
# ----------------------------------------

model = LogisticRegression(max_iter=2000)
model.fit(X, y)

accuracy = model.score(X, y)
print(f"Training accuracy: {accuracy*100:.2f}%")

# ----------------------------------------
# 4. Prediction by Parental Education Level
# ----------------------------------------

edu_predictions = []
median_vals = np.median(X, axis=0)

for lvl in range(len(EDU_LEVELS)):
    test_sample = median_vals.copy()
    test_sample[0] = lvl  # change parent education
    prob = model.predict_proba([test_sample])[0][1]
    edu_predictions.append(prob * 100)

# ----------------------------------------
# 5. Plot Result
# ----------------------------------------

plt.figure(figsize=(8,5))
plt.bar(EDU_LEVELS, edu_predictions)
plt.title("Predicted Education Success % by Family Background (Cambodia)")
plt.ylabel("Predicted Success Probability (%)")
plt.xlabel("Parental Education Level")
plt.savefig("edu_success_advanced_cambodia.jpg")
plt.close()

print("Saved graph: edu_success_advanced_cambodia.jpg")