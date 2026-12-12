# Suggested cluster names

Each section selects the highest common-space TF-IDF silhouette for its matrix level and category view; mean pairwise ARI stability breaks exact ties.
Names are automatic skill combinations, not validated job titles. Cluster IDs are specific to each run and may change if inputs or settings change.

## description / four_categories

PCA, k=15, best seed=251, silhouette=0.0699, ARI stability=0.5174.

| Cluster | Suggested skill-based name | Rows | Common skills |
|---:|---|---:|---|
| 0 | AWS + Azure + GCP | 322 | AWS (78.6%); Azure (68.0%); Python (60.2%); GCP (41.0%); SQL (23.9%); Kubernetes (13.4%); Databricks (11.5%); Terraform (10.9%) |
| 1 | C++ + Java + Python | 259 | C++ (90.7%); Python (81.5%); Java (47.5%); Golang (29.3%); C# (27.4%); Linux (26.3%); C (23.9%); AWS (23.6%) |
| 2 | Power_BI + DAX + SQL | 231 | Power_BI (100.0%); SQL (87.0%); DAX (66.2%); Power_Query (47.6%); Azure (39.8%); Python (36.8%); Microsoft_Fabric (34.6%); Excel (19.5%) |
| 3 | Tableau + Power_BI + Excel | 373 | SQL (90.1%); Tableau (71.6%); Power_BI (69.4%); Excel (60.3%); Python (59.5%); R (39.7%); Databricks (13.4%); AWS (10.5%) |
| 4 | Windows + PowerShell + EDR | 403 | Windows (56.3%); PowerShell (53.3%); Linux (49.6%); Azure (49.4%); Python (40.9%); Active_Directory (37.0%); EDR (37.0%); Entra_ID (36.2%) |
| 5 | Selenium + Playwright + Postman | 291 | Selenium (78.0%); Playwright (66.3%); Python (48.1%); Java (47.8%); SQL (45.7%); JavaScript (38.5%); Postman (36.1%); GitHub (34.0%) |
| 6 | PostgreSQL + Java + Python | 1130 | Python (51.6%); AWS (33.5%); SQL (32.7%); PostgreSQL (19.3%); Java (18.1%); Kubernetes (16.7%); Kafka (14.7%); Azure (13.0%) |
| 7 | PyTorch + TensorFlow + Python | 381 | PyTorch (99.0%); Python (87.7%); TensorFlow (74.0%); C++ (37.8%); AWS (32.0%); Scikit-learn (27.6%); Azure (23.1%); Kubernetes (18.1%) |
| 8 | iOS + Android + Kotlin | 226 | iOS (80.5%); Android (73.9%); Kotlin (58.4%); Swift (54.9%); SwiftUI (35.0%); React (28.3%); React_Native (23.5%); Java (23.0%) |
| 9 | Oracle + PL-SQL + SQL | 184 | Oracle (89.7%); SQL (89.1%); PL-SQL (71.7%); Linux (48.9%); Python (26.1%); Git (23.4%); AWS (21.7%); PostgreSQL (20.7%) |
| 10 | Kubernetes + Terraform + AWS | 845 | Kubernetes (84.5%); AWS (73.4%); Python (71.6%); Terraform (71.1%); Linux (47.3%); Docker (46.6%); Bash (38.8%); Azure (37.9%) |
| 11 | Salesforce + Apex + Lightning_Web_Components | 185 | Salesforce (100.0%); Apex (88.6%); Lightning_Web_Components (74.6%); SOQL (44.9%); Visualforce (33.5%); Git (32.4%); SOSL (30.3%); JavaScript (28.6%) |
| 12 | React + TypeScript + JavaScript | 385 | React (84.7%); TypeScript (76.9%); JavaScript (74.8%); CSS (57.1%); HTML (50.1%); AWS (35.1%); Git (29.9%); Angular (28.3%) |
| 13 | dbt + Snowflake + SQL | 348 | SQL (92.0%); Python (65.2%); Snowflake (62.6%); dbt (60.6%); Databricks (29.0%); Airflow (27.3%); Tableau (27.0%); Looker (25.6%) |
| 14 | SQL_Server + SQL + Oracle | 318 | SQL (99.7%); SQL_Server (89.9%); Azure (39.9%); PostgreSQL (36.2%); Oracle (34.0%); T-SQL (27.4%); AWS (26.4%); Python (25.8%) |

## description / six_categories

PCA, k=15, best seed=57, silhouette=0.0641, ARI stability=0.6497.

| Cluster | Suggested skill-based name | Rows | Common skills |
|---:|---|---:|---|
| 0 | Computer_Vision + C++ + Machine_Learning | 303 | Python (83.8%); Machine_Learning (82.8%); Computer_Vision (77.9%); C++ (70.3%); PyTorch (65.0%); Deep_Learning (58.1%); TensorFlow (43.6%); OpenCV (25.1%) |
| 1 | Large_Language_Models_(LLMs) + Machine_Learning + Retrieval-Augmented_Generation_(RAG) | 391 | Machine_Learning (89.0%); Large_Language_Models_(LLMs) (85.2%); Python (81.1%); Retrieval-Augmented_Generation_(RAG) (52.4%); Agentic_AI (49.9%); PyTorch (48.8%); Generative_AI (45.5%); AWS (43.2%) |
| 2 | Oracle + SQL + SQL_Server | 403 | SQL (94.5%); Oracle (64.8%); SQL_Server (59.8%); Disaster_Recovery (35.5%); PostgreSQL (35.0%); PL-SQL (34.2%); ETL (31.5%); Linux (31.3%) |
| 3 | SIEM + Vulnerability_Management + EDR | 303 | SIEM (78.5%); Vulnerability_Management (64.0%); EDR (50.8%); Firewall (41.6%); Python (38.3%); Azure (36.3%); PowerShell (35.3%); Linux (33.0%) |
| 4 | Distributed_Systems + Observability + Golang | 426 | Distributed_Systems (74.6%); Python (70.0%); Observability (65.0%); Kubernetes (63.1%); AWS (53.5%); Golang (52.8%); CI-CD (47.4%); Java (43.4%) |
| 5 | Terraform + Kubernetes + Infrastructure_as_Code_(IaC) | 688 | AWS (77.5%); CI-CD (77.5%); Terraform (74.4%); Kubernetes (71.9%); Python (68.9%); Infrastructure_as_Code_(IaC) (60.8%); Linux (50.6%); Azure (47.4%) |
| 6 | Power_BI + Excel + SQL | 456 | SQL (88.6%); Power_BI (87.5%); Excel (58.1%); Tableau (52.9%); Python (42.5%); Data_Visualization (35.3%); Data_Modeling (29.6%); Statistics (28.9%) |
| 7 | iOS + Android + Kotlin | 223 | iOS (79.8%); Android (73.5%); Kotlin (59.2%); Swift (54.7%); CI-CD (43.0%); SwiftUI (35.4%); Agile (31.8%); REST_API (31.8%) |
| 8 | React + TypeScript + JavaScript | 333 | React (88.6%); TypeScript (80.8%); JavaScript (76.6%); CSS (64.3%); HTML (55.9%); REST_API (40.5%); Agile (40.2%); CI-CD (38.7%) |
| 9 | Test_Automation + Selenium + Playwright | 326 | Test_Automation (77.0%); CI-CD (73.9%); Selenium (69.0%); Agile (66.6%); Playwright (59.8%); Python (47.5%); Java (44.8%); SQL (41.7%) |
| 10 | Statistics + R + SQL | 337 | Python (89.9%); SQL (87.5%); Statistics (76.6%); Machine_Learning (65.3%); R (59.9%); Data_Visualization (46.9%); AWS (30.0%); Tableau (28.8%) |
| 11 | Salesforce + Apex + Lightning_Web_Components | 179 | Salesforce (100.0%); Apex (91.1%); Lightning_Web_Components (76.5%); REST_API (52.0%); CI-CD (50.8%); Agile (48.6%); SOAP_API (47.5%); SOQL (45.8%) |
| 12 | Data_Modeling + SQL + ETL | 596 | SQL (81.2%); Data_Modeling (61.2%); Python (53.4%); ETL (51.0%); Data_Architecture (39.9%); Databricks (39.3%); Snowflake (39.1%); ELT (37.6%) |
| 13 | PostgreSQL + Java + Agile | 576 | Python (50.3%); AWS (47.4%); CI-CD (44.1%); Agile (41.5%); PostgreSQL (37.0%); SQL (37.0%); Java (36.8%); Kubernetes (33.7%) |
| 14 | Firewall + VPNs + BGP | 341 | Firewall (78.9%); VPNs (56.3%); DNS (53.1%); BGP (50.7%); TCP-IP (46.6%); OSPF (44.6%); DHCP (40.8%); Azure (40.5%) |

## listing / four_categories

SVD, k=15, best seed=57, silhouette=0.0881, ARI stability=0.4988.

| Cluster | Suggested skill-based name | Rows | Common skills |
|---:|---|---:|---|
| 0 | C++ + Python + Java | 295 | C++ (100.0%); Python (82.4%); Java (38.6%); C# (28.1%); Linux (26.4%); AWS (24.4%); Golang (24.4%); PyTorch (23.7%) |
| 1 | Azure + PowerShell + Windows | 591 | Azure (81.6%); AWS (58.5%); PowerShell (42.0%); Python (40.8%); Windows (33.2%); Linux (27.9%); Terraform (27.7%); Entra_ID (22.8%) |
| 2 | Salesforce + Apex + Lightning_Web_Components | 306 | Salesforce (100.0%); Apex (81.4%); Lightning_Web_Components (70.3%); SOQL (33.0%); JavaScript (29.1%); Visualforce (23.2%); Git (21.9%); SOSL (21.6%) |
| 3 | Golang + Java + Python | 484 | Python (87.6%); Golang (54.3%); Kubernetes (53.5%); Java (51.9%); AWS (41.5%); Docker (29.5%); PostgreSQL (28.9%); Kafka (26.0%) |
| 4 | Tableau + Power_BI + Excel | 505 | SQL (86.9%); Tableau (75.4%); Power_BI (75.0%); Excel (59.4%); Python (54.7%); R (25.5%); Snowflake (14.9%); Databricks (12.1%) |
| 5 | React + TypeScript + JavaScript | 663 | React (85.4%); TypeScript (67.9%); JavaScript (64.0%); CSS (44.3%); Python (39.4%); HTML (38.5%); AWS (32.4%); Git (25.3%) |
| 6 | Kubernetes + Terraform + AWS | 1018 | Kubernetes (84.3%); AWS (76.4%); Terraform (71.3%); Python (69.7%); Linux (47.6%); Docker (45.6%); Bash (39.7%); Ansible (39.0%) |
| 7 | PyTorch + TensorFlow + Scikit-learn | 445 | PyTorch (98.7%); Python (84.9%); TensorFlow (82.7%); AWS (40.4%); Scikit-learn (39.8%); C++ (32.1%); Azure (31.2%); Kubernetes (29.0%) |
| 8 | Power_BI + DAX + SQL | 310 | Power_BI (100.0%); SQL (88.1%); DAX (74.8%); Power_Query (54.5%); Azure (46.5%); Python (31.3%); Microsoft_Fabric (30.3%); Azure_Data_Factory (27.7%) |
| 9 | Selenium + SQL + Java | 1604 | Python (53.9%); SQL (43.4%); AWS (29.2%); Java (17.6%); Selenium (16.5%); Playwright (13.0%); Git (12.3%); GitHub (12.0%) |
| 10 | Databricks + SQL + Spark | 441 | Databricks (95.5%); SQL (77.3%); Python (70.1%); Azure (61.7%); Spark (44.2%); AWS (42.2%); Delta_Lake (31.1%); Git (30.6%) |
| 11 | EDR + PowerShell + Linux | 223 | EDR (100.0%); Python (36.8%); Linux (36.3%); Azure (34.1%); PowerShell (31.8%); AWS (27.8%); Windows (24.7%); Active_Directory (19.3%) |
| 12 | iOS + Android + Swift | 261 | iOS (85.8%); Android (69.3%); Swift (62.5%); Kotlin (54.8%); SwiftUI (38.7%); Java (24.1%); React (21.1%); Objective-C (17.6%) |
| 13 | SQL + SQL_Server + Oracle | 615 | SQL (95.9%); SQL_Server (59.3%); Oracle (51.2%); Python (34.8%); Azure (28.0%); PostgreSQL (27.8%); PL-SQL (25.5%); AWS (24.1%) |
| 14 | SAP_S-4HANA + SAP_Fiori | 96 | SAP_S-4HANA (100.0%); SAP_Fiori (24.0%); SAP_ECC (9.4%); Jira (3.1%); Power_BI (3.1%); SAP_HANA (3.1%); Excel (2.1%); Snowflake (2.1%) |

## listing / six_categories

SVD, k=15, best seed=251, silhouette=0.0741, ARI stability=0.7201.

| Cluster | Suggested skill-based name | Rows | Common skills |
|---:|---|---:|---|
| 0 | Databricks + Data_Architecture + Data_Modeling | 515 | SQL (71.7%); Databricks (69.9%); Data_Modeling (64.9%); Data_Architecture (63.5%); Python (59.4%); ETL (55.3%); Azure (52.0%); Machine_Learning (50.9%) |
| 1 | Power_BI + SQL + Data_Modeling | 535 | SQL (91.0%); Power_BI (71.4%); Data_Modeling (57.9%); ETL (48.2%); Python (43.9%); DAX (43.0%); dbt (36.6%); Snowflake (36.4%) |
| 2 | React + TypeScript + JavaScript | 473 | React (89.2%); JavaScript (77.6%); TypeScript (77.0%); CSS (62.2%); HTML (53.5%); CI-CD (45.2%); Agile (45.0%); REST_API (39.7%) |
| 3 | Terraform + Kubernetes + Infrastructure_as_Code_(IaC) | 1063 | AWS (79.3%); CI-CD (77.7%); Terraform (77.0%); Kubernetes (72.7%); Python (71.4%); Infrastructure_as_Code_(IaC) (60.8%); Azure (47.1%); Linux (45.7%) |
| 4 | Machine_Learning + PyTorch + Deep_Learning | 620 | Machine_Learning (92.4%); Python (84.2%); PyTorch (67.4%); TensorFlow (49.8%); C++ (49.4%); Deep_Learning (49.2%); Computer_Vision (46.5%); AWS (30.8%) |
| 5 | SQL + Tableau + Statistics | 658 | SQL (88.4%); Python (65.8%); Statistics (58.8%); Tableau (57.4%); Power_BI (55.0%); Data_Visualization (49.1%); Excel (43.6%); R (41.9%) |
| 6 | Salesforce + Apex + Lightning_Web_Components | 302 | Salesforce (100.0%); Apex (82.5%); Lightning_Web_Components (71.2%); Agile (51.7%); CI-CD (45.4%); REST_API (43.0%); SOAP_API (40.7%); SOQL (33.4%) |
| 7 | Kotlin + React + Python | 138 | Kotlin (97.1%); Python (94.9%); React (65.9%); React_Native (37.0%); Vue.js (34.1%); Machine_Learning (26.8%); TypeScript (22.5%); JavaScript (19.6%) |
| 8 | Firewall + VPNs + BGP | 485 | Firewall (62.1%); VPNs (45.4%); BGP (41.9%); DNS (41.2%); TCP-IP (38.1%); OSPF (37.3%); Azure (34.8%); DHCP (30.9%) |
| 9 | SIEM + Vulnerability_Management + EDR | 406 | SIEM (80.5%); Vulnerability_Management (66.5%); EDR (57.4%); Firewall (52.0%); IDS (40.9%); Python (35.7%); Azure (34.0%); IPS (33.5%) |
| 10 | Test_Automation + Selenium + Playwright | 402 | Test_Automation (75.1%); CI-CD (74.4%); Selenium (68.9%); Agile (67.7%); Playwright (56.7%); Java (45.8%); Python (43.5%); SQL (38.6%) |
| 11 | Java + Distributed_Systems + PostgreSQL | 982 | Python (58.9%); AWS (49.2%); Java (41.6%); Kubernetes (35.9%); CI-CD (33.5%); Distributed_Systems (33.2%); Observability (28.5%); PostgreSQL (28.1%) |
| 12 | iOS + Android + Swift | 267 | iOS (85.0%); Android (70.0%); Swift (60.3%); Kotlin (53.2%); CI-CD (40.1%); SwiftUI (37.8%); Agile (35.2%); REST_API (34.8%) |
| 13 | Large_Language_Models_(LLMs) + Retrieval-Augmented_Generation_(RAG) + Machine_Learning | 461 | Large_Language_Models_(LLMs) (92.0%); Machine_Learning (82.0%); Python (80.7%); Retrieval-Augmented_Generation_(RAG) (65.7%); Agentic_AI (65.1%); Fine-Tuning (52.9%); LangChain (45.1%); Generative_AI (41.4%) |
| 14 | SQL + Oracle + SQL_Server | 550 | SQL (95.1%); Oracle (60.4%); SQL_Server (56.9%); Disaster_Recovery (34.4%); Python (32.0%); PostgreSQL (31.8%); Azure (31.6%); ETL (31.6%) |
