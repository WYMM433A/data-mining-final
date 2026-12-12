# Interpreted cluster names: description-level data

These are suggested human-readable names for the current selected runs, informed
by their common and distinctive skills and their job-family mix. They are not
algorithm-generated job titles, and some clusters mix multiple roles. Cluster IDs
are specific to this dataset and run; review these names if the analysis is rerun.

The four- and six-category views use different feature spaces and are selected
separately. The main description-level matrix avoids counting reposted listings
multiple times. These names do not describe the overlapping subspace clusters.

## Four-category view: PCA, k=15, seed 251

Sampled TF-IDF silhouette: 0.0699; mean pairwise run-stability ARI: 0.5174.

| Cluster | Suggested name | Description groups | Supporting skills |
|---:|---|---:|---|
| 0 | Mixed cloud platforms | 322 | AWS, Azure, GCP |
| 1 | C++ and multi-language development | 259 | C++, Python, Java |
| 2 | Power BI data modeling | 231 | Power BI, DAX, SQL |
| 3 | BI reporting and analytics | 373 | Tableau, Power BI, Excel |
| 4 | Windows and security infrastructure | 403 | Windows, PowerShell, EDR |
| 5 | Software test automation | 291 | Selenium, Playwright, Postman |
| 6 | Mixed software and infrastructure | 1,130 | Python, AWS, SQL |
| 7 | Machine-learning frameworks | 381 | PyTorch, TensorFlow, Python |
| 8 | Mobile application development | 226 | iOS, Android, Kotlin |
| 9 | Oracle database development | 184 | Oracle, PL-SQL, SQL |
| 10 | Cloud infrastructure and DevOps | 845 | Kubernetes, Terraform, AWS |
| 11 | Salesforce development | 185 | Salesforce, Apex, Lightning Web Components |
| 12 | Front-end web development | 385 | React, TypeScript, JavaScript |
| 13 | Analytics data engineering | 348 | dbt, Snowflake, SQL |
| 14 | SQL Server and database systems | 318 | SQL Server, SQL, Oracle |

## Six-category view: PCA, k=15, seed 57

Sampled TF-IDF silhouette: 0.0641; mean pairwise run-stability ARI: 0.6497.

| Cluster | Suggested name | Description groups | Supporting skills |
|---:|---|---:|---|
| 0 | Computer vision and machine learning | 303 | Computer vision, C++, machine learning |
| 1 | Generative AI and LLMs | 391 | LLMs, machine learning, RAG |
| 2 | Database administration and SQL | 403 | Oracle, SQL, SQL Server |
| 3 | Cybersecurity operations | 303 | SIEM, vulnerability management, EDR |
| 4 | Distributed systems and observability | 426 | Distributed systems, observability, Golang |
| 5 | Cloud infrastructure and DevOps | 688 | Terraform, Kubernetes, infrastructure as code |
| 6 | BI reporting and analytics | 456 | Power BI, Excel, SQL |
| 7 | Mobile application development | 223 | iOS, Android, Kotlin |
| 8 | Front-end web development | 333 | React, TypeScript, JavaScript |
| 9 | Software test automation | 326 | Test automation, Selenium, Playwright |
| 10 | Statistics and data science | 337 | Statistics, R, SQL |
| 11 | Salesforce development | 179 | Salesforce, Apex, Lightning Web Components |
| 12 | Data engineering and modeling | 596 | Data modeling, SQL, ETL |
| 13 | Mixed software development | 576 | PostgreSQL, Java, Agile |
| 14 | Network infrastructure and security | 341 | Firewall, VPNs, BGP |

See [selected_cluster_profiles.csv](./selected_cluster_profiles.csv) for skill
prevalence and family counts, [cluster_names.md](./cluster_names.md) for
automatically generated names across all selected runs, and
[assignments.csv](./assignments.csv) for posting-level assignments.
