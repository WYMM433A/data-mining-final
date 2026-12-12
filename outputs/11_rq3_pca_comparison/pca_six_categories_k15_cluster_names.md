# Suggested PCA cluster names

These labels describe the **six-category, PCA + K-means, k=15** best-inertia
run (seed 57). They are interpretations of common skills, not names produced
by the algorithm. Some clusters contain mixed roles.

| Cluster | Suggested name | Postings | Example common skills |
|---:|---|---:|---|
| 0 | Database administration | 437 | SQL, Oracle, SQL Server |
| 1 | Site reliability and observability | 452 | Observability, Kubernetes, distributed systems |
| 2 | Salesforce development | 180 | Salesforce, Apex, LWC |
| 3 | Front-end web development | 395 | React, TypeScript, JavaScript |
| 4 | Generative AI and LLMs | 386 | Machine learning, LLMs, Python |
| 5 | Software test automation | 347 | Test automation, Selenium, Playwright |
| 6 | Data engineering and governance | 632 | SQL, data quality, data engineering |
| 7 | Network infrastructure and security | 330 | Firewalls, routing, Cisco |
| 8 | Data science and machine learning | 332 | Python, machine learning, SQL |
| 9 | General software development | 596 | Java, Python, REST API |
| 10 | Cloud infrastructure and DevOps | 716 | AWS, Kubernetes, Terraform |
| 11 | Business intelligence and analytics | 569 | Data visualization, SQL, Power BI |
| 12 | Cybersecurity operations | 383 | Cybersecurity, incident response, SIEM |
| 13 | Computer vision and robotics | 298 | Computer vision, C++, machine learning |
| 14 | SAP systems | 82 | SAP, S/4HANA, data migration |

Cluster IDs and names apply only to this specific run; they may change if the
input data or clustering settings change. See [assignments.csv](./assignments.csv)
for the posting-level labels and [comparison_metrics.csv](./comparison_metrics.csv)
for the run metrics. This is separate from the overlapping subspace clusters.
