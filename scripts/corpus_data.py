"""Shared 12 synthetic + latest user resume corpus (39 resume x JD pairs) and geometry helper."""
import contextlib
import json
import sqlite3
from pathlib import Path

import pdfplumber

REPO = Path(__file__).resolve().parents[1]

SYNTHETIC_RESUMES = {
    "01_junior_swe": """# Maya Lin
Seattle, WA | 206-555-0142 | maya.lin@example.edu | [GitHub](https://github.com/mayalin) | [LinkedIn](https://linkedin.com/in/mayalin)

## Summary
Computer Science graduate with backend API, SQL, and automated testing experience building containerized web services.

## Education
University of Washington, Seattle, WA
B.S. in Computer Science, Jun 2025

## Experience
Software Engineering Intern | CloudScale Systems | Jun 2024 -- Sep 2024
- Built FastAPI microservices backed by PostgreSQL handling 1,200 req/s and cutting p95 latency from 240ms to 110ms.
- Wrote 85 pytest integration tests in GitHub Actions CI, raising branch coverage from 61% to 88%.

## Projects
TaskQueue Engine | [GitHub](https://github.com/mayalin/tq) | Python, Redis, Docker | Jan 2025 -- Mar 2025
- Implemented priority job scheduling with Redis streams and dead-letter retries reducing dropped tasks to 0%.

## Technical Skills
**Languages**: Python, TypeScript, SQL, Go
**Frameworks & Tools**: FastAPI, React, Docker, PostgreSQL, Redis, GitHub Actions
""",

    "02_senior_staff_ml": """# Marcus Vance
San Francisco, CA | 415-555-0199 | mvance@example.com | [LinkedIn](https://linkedin.com/in/mvance) | [GitHub](https://github.com/mvance)

## Summary
Staff Machine Learning Engineer with 8+ years scaling distributed training, retrieval systems, and low-latency inference platforms serving 40M+ daily active users across multi-region clusters.

## Experience
Staff Machine Learning Engineer | Hyperion AI Corp | Jan 2023 -- Present
- Architected multi-node PyTorch FSDP training pipeline over 128 H100 GPUs reducing epoch wall-clock time by 52% and cloud compute spend by $1.4M/year.
- Led 9-engineer ranking & retrieval org shipping two-stage semantic search (FAISS + cross-encoder) that boosted conversion by 14.3% across 40M DAU.
- Built Triton Inference Server deployment with INT8 TensorRT quantization holding p99 latency at 18ms under 25,000 QPS.

Senior ML Engineer | DataPulse Technologies | Mar 2020 -- Dec 2022
- Designed real-time streaming feature store over Apache Kafka and Feast cutting feature staleness from 4 hours to 12 seconds.
- Trained gradient-boosted fraud classifiers improving precision-recall AUC from 0.74 to 0.93 and saving $3.8M annually.
- Automated model drift monitoring and canary rollbacks using Prometheus, Grafana, and Kubernetes operators.

Machine Learning Engineer | Veridian Labs | Jul 2018 -- Feb 2020
- Productionized BERT sequence-labeling NER service processing 2.5M clinical documents/week at 96.4% F1 score.
- Built Spark ETL pipelines transforming 18 TB/month of raw telemetry into parquet training datasets with 99.95% SLA.

Software Engineer | Northstar Analytics | Jun 2016 -- Jun 2018
- Developed RESTful Python/Flask scoring APIs and PostgreSQL schemas powering automated credit underwriting.

## Projects
OpenEval Distributed Benchmark Suite | [GitHub](https://github.com/mvance/openeval) | PyTorch, Ray, vLLM | Feb 2024 -- Aug 2024
- Released open-source LLM evaluation harness with 2,400 GitHub stars and 18 community contributors.

## Education
Stanford University, Stanford, CA
M.S. in Computer Science (AI Track), Jun 2016
University of California, Berkeley, Berkeley, CA
B.S. in Electrical Engineering & Computer Sciences, May 2014

## Technical Skills
**ML & DL**: PyTorch, TensorRT, Triton, vLLM, Hugging Face, XGBoost, LightGBM, Scikit-learn
**Data & Infra**: Spark, Kafka, Ray, Kubernetes, Docker, AWS, Terraform, Prometheus, PostgreSQL
""",

    "03_long_proj_0links": """# Priya Nair
Austin, TX | 512-555-0188 | priya.nair@example.org | github.com/priyanair

## Education
University of Texas at Austin, Austin, TX
B.S. in Electrical and Computer Engineering, May 2025

## Projects
Autonomous Multi-Agent Distributed Telemetry Correlation and Root-Cause Analysis Engine (Capstone Research) | Python, Kafka, PyTorch | Sep 2024 -- May 2025
- Correlated 1.8M log lines/hour across 42 microservices with an ensemble anomaly detector reaching 0.91 F1 score.

Cross-Lingual Low-Resource Medical Triage Question Answering System with Citation Verification | FastAPI, FAISS, Docker | Jan 2025 -- Apr 2025
- Reduced unsupported clinical claims by 63% using reciprocal rank fusion and deterministic evidence grounding.

Real-Time Edge Vision Defect Detection Pipeline for High-Speed Semiconductor Wafer Inspection | ONNX, OpenCV, C++ | Aug 2024 -- Dec 2024
- Achieved 97.8% defect recall at 120 FPS on Jetson Orin hardware with INT8 calibration.

## Technical Skills
**Languages**: Python, C++, SQL
**Frameworks**: PyTorch, FastAPI, Docker, Kafka, FAISS
""",

    "04_short_proj_3links": """# Liam O'Connor
Dublin, Ireland | +353-1-555-0192 | liam@example.ie | github.com/liamoc | linkedin.com/in/liamoc

## Projects
VectorDB [Live Demo](https://demo.example.ie/vdb) | [GitHub](https://github.com/liamoc/vdb) | [Paper](https://arxiv.org/abs/2501.0001) | Rust, SIMD | Jan 2025 -- Mar 2025
- Built HNSW index in Rust achieving 4.2x faster recall@10 queries than baseline pure-Python ANN search.

ChatOps Bot [Live Demo](https://demo.example.ie/bot) | [GitHub](https://github.com/liamoc/bot) | [Docs](https://docs.example.ie/bot) | FastAPI, Slack SDK | Oct 2024 -- Dec 2024
- Automated incident triage across 14 engineering channels, cutting mean time to acknowledge by 38%.

## Experience
Backend Developer | Emerald Cloud Ltd | Jun 2024 -- Sep 2024
- Migrated 12 legacy endpoints to async FastAPI with PostgreSQL connection pooling, saving 35% CPU overhead.

## Education
Trinity College Dublin, Dublin, Ireland
B.A. in Computer Science, May 2025

## Technical Skills
**Languages**: Rust, Python, Go, SQL
**Tools**: Docker, PostgreSQL, FastAPI, GitHub Actions
""",

    "05_long_company_exp": """# Nadia Al-Mansoor
Riyadh, Saudi Arabia | nadia.mansoor@example.com | linkedin.com/in/nadiamansoor

## Experience
Senior Principal Distributed Systems & Cloud Infrastructure Engineer | King Abdullah Financial District Digital Transformation Authority | Mar 2022 -- Present
- Re-architected multi-region Kubernetes service mesh supporting 120+ financial microservices with 99.99% uptime.
- Reduced cross-AZ egress costs by $420,000 annually via topology-aware routing and gRPC compression.

Lead Platform Reliability & Site Engineering Specialist | International Telecommunications Infrastructure Consortium Middle East | Jan 2019 -- Feb 2022
- Consolidated 18 disparate Jenkins pipelines into declarative Terraform + GitHub Actions workflows across 40 engineers.

## Education
King Fahd University of Petroleum and Minerals (KFUPM), Dhahran, Saudi Arabia
B.Sc. in Computer Science and Software Engineering, May 2018

## Technical Skills
**Cloud & Platform**: Kubernetes, Terraform, AWS, gRPC, Prometheus, GitHub Actions, Python, Go
""",

    "06_non_ascii_intl": """# Jos\u00e9 \u00c1lvarez-Mu\u00f1oz
Z\u00fcrich, Switzerland | +41-44-555-0133 | jose.alvarez@example.ch | [LinkedIn](https://linkedin.com/in/jose-alvarez) | [GitHub](https://github.com/josealvarez)

## Summary
Ing\u00e9nieur en apprentissage automatique with experience at \u00c9cole Polytechnique F\u00e9d\u00e9rale de Lausanne (EPFL) and M\u00fcller-Stra\u00dfe Robotics GmbH.

## Education
\u00c9cole Polytechnique F\u00e9d\u00e9rale de Lausanne (EPFL), Lausanne, Switzerland
M.Sc. in Data Science & Applied Mathematics, Jul 2024

## Experience
Research Engineer | M\u00fcller-Stra\u00dfe Autonomous Systems GmbH | Z\u00fcrich | Sep 2024 -- Present
- Deployed sensor-fusion Kalman filters achieving 1.9 cm localization RMSE across 600 km of alpine test routes.
- Published internal benchmark comparing PyTorch TensorRT vs ONNX Runtime — latency dropped 42% (24 ms \u2192 14 ms).

## Projects
R\u00e9seau Optique Cr\u00e9dit | [D\u00e9mo](https://example.ch/demo) | Python, Scikit-learn | Feb 2024 -- Jun 2024
- Evaluated calibration shifts on multilingual customer support logs across Fran\u00e7ais, Deutsch, and Espa\u00f1ol.

## Technical Skills
**Languages**: Python, C++, SQL
**Stack**: PyTorch, ONNX, TensorRT, Docker, Git
""",

    "07_dense_bullets": """# Ethan Brooks
Chicago, IL | 312-555-0177 | ethan.brooks@example.com | github.com/ebrooks

## Summary
Senior Data Engineer specializing in lakehouse architectures, high-throughput streaming ETL, SQL query tuning, and cost governance across petabyte-scale cloud warehouses.

## Experience
Senior Data Engineer | Midwest Freight Exchange | Feb 2022 -- Present
- Consolidated 140 legacy nightly Informatica workflows into 28 incremental dbt + Apache Spark pipelines running on Databricks Unity Catalog, cutting batch SLA runtime from 6.5 hours to 58 minutes and reducing annual compute expenditure by $310K across 14 business units.
- Engineered real-time Debezium CDC ingestion pipelines streaming 4.2B PostgreSQL transaction events per month into Apache Iceberg tables via Kafka Connect, enabling sub-minute dispatch visibility while maintaining strict exactly-once delivery guarantees and schema evolution validation.
- Designed automated data-quality circuit breakers using Great Expectations and SQL assertions covering 380 critical KPI tables, preventing 19 upstream schema-drift incidents from reaching executive revenue dashboards over four consecutive quarters.
- Partnered with 6 product and finance squads to optimize Snowflake warehouse clustering keys, materialized views, and partition pruning strategies, cutting BI dashboard p95 query latency by 64% (from 11.4s to 4.1s).

Data Engineer | Lakefront Retail Group | Jul 2019 -- Jan 2022
- Built Python Airflow DAGs orchestrating 90+ third-party SaaS and ERP connectors into S3 and Redshift, improving upstream data completeness from 91% to 99.7% with automated Slack PagerDuty alerting.
- Implemented customer-churn propensity scoring pipelines combining SQL behavioral features with LightGBM, contributing $1.1M in retained recurring subscription revenue across targeted lifecycle campaigns.

## Education
University of Illinois Urbana-Champaign, Urbana, IL
B.S. in Statistics & Computer Science, May 2019

## Technical Skills
**Data Engineering**: Apache Spark, Kafka, Airflow, dbt, Snowflake, Databricks, Iceberg, Redshift
**Languages & DB**: Python, SQL, PostgreSQL, Docker, Terraform, GitHub Actions
""",

    "08_sparse_bullets": """# Hannah Kim
Boston, MA | hannah.kim@example.com | linkedin.com/in/hannahkim

## Experience
Software Developer | BayState Health Tech | Jan 2024 -- Present
- Maintained Python REST APIs and Postgres migrations for patient scheduling portal.

Junior Analyst | Beacon Consulting | Jun 2022 -- Dec 2023
- Generated weekly KPI reports using SQL and Excel.

## Education
Boston University, Boston, MA
B.A. in Computer Science, May 2022

## Technical Skills
**Skills**: Python, SQL, PostgreSQL, Git
""",

    "09_non_tech_finance": """# Claire Henderson, CFA
New York, NY | 212-555-0164 | claire.henderson@example.com | linkedin.com/in/clairehenderson

## Executive Profile
Senior FP&A and Corporate Treasury Manager with 7 years leading capital allocation modeling, M&A due diligence, GAAP/IFRS reporting, and working-capital optimization for $800M+ industrial enterprises.

## Professional History
Senior Financial Planning & Analysis Manager | Atlantic Precision Holdings | Mar 2021 -- Present
- Directed annual $840M operating budget and 13-week cash-flow forecast across 9 North American manufacturing plants, reducing forecast variance from 6.8% to 1.9%.
- Led financial due diligence and valuation modeling (DCF, LBO, comparable multiples) for three bolt-on acquisitions totaling $145M enterprise value.
- Negotiated revolving credit facility covenants saving $620K in annual interest expense and expanding liquidity headroom by $35M.

Financial Analyst | Mercer Industrial Partners | Jun 2018 -- Feb 2021
- Built automated variance-bridge workbooks consolidating ERP general ledger actuals across 14 cost centers, cutting monthly close cycle from 9 business days to 5 days.
- Audited capital expenditure proposals totaling $52M, rejecting low-ROIC requests to raise portfolio IRR from 13% to 17.4%.

## Certifications & Licenses
- Chartered Financial Analyst (CFA) Charterholder, CFA Institute (Aug 2021)
- Financial Modeling & Valuation Analyst (FMVA), Corporate Finance Institute (May 2019)

## Academic Background
New York University (Stern School of Business), New York, NY
B.S. in Finance & Accounting, May 2018

## Core Competencies
**Finance & Strategy**: FP&A, M&A Valuation (DCF/LBO), 13-Week Cash Forecasting, GAAP/IFRS, Treasury, Capital Allocation
**Tools**: Excel (VBA/Power Query), SAP S/4HANA, Anaplan, NetSuite, Power BI, SQL
""",

    "10_reordered_edu_long": """# Tobias Lindqvist
Stockholm, Sweden | tobias.l@example.se | github.com/tobiasl

## Technical Skills
**Core**: Go, Rust, Kubernetes, gRPC, PostgreSQL, Terraform

## Projects
MeshProxy | [Source](https://github.com/tobiasl/meshproxy) | Go, eBPF | Mar 2025 -- May 2025
- Intercepted pod-to-pod TCP sockets via eBPF sockops reducing sidecar CPU consumption by 29%.

## Experience
Systems Engineer | NordicGrid AB | Jan 2023 -- Present
- Operated 300-node bare-metal Kubernetes cluster with zero unplanned downtime over 18 months.

## Honors & Awards
- Nordic Distributed Systems Hackathon Winner | Royal Institute Hackathon Committee | Nov 2024

## Education
KTH Royal Institute of Technology & Technical University of Munich (Joint Erasmus Mundus Track), Stockholm & Munich
M.Sc. in Distributed Computing & Cloud Systems Infrastructure, Jun 2023
""",

    "11_special_chars": """# Raj Patel
Toronto, Canada | raj.patel@example.ca | github.com/rajpatel

## Summary
Quant & Backend Engineer building C++20/Python pricing engines, R&D backtesters, and S&P 500 execution analytics achieving 99.9% uptime & sub-50\u00b5s jitter.

## Experience
Quant Developer | MapleLeaf Capital (R&D Division) | May 2022 -- Present
- Engineered C++ & Python option-pricing service computing ~100% Greeks across $4.2B notional books with <0.01% error vs benchmark.
- Reduced tail latency \u2192 42% (180\u00b5s \u2192 104\u00b5s) via lock-free ring buffers and cache_aligned structs (O(N^2) -> O(N log N)).

## Education
University of Waterloo, Waterloo, Canada
B.Math in Computational Finance & CS, Apr 2022

## Technical Skills
**Languages & Tech**: C++20, C#, Python, F&O Analytics, SQL, R&D Tooling, S&P_500 Feeds
""",

    "12_two_page_cv": """# Dr. Elena Rostova
London, UK | +44-20-7946-0192 | e.rostova@example.ac.uk | github.com/erostova | linkedin.com/in/erostova

## Summary
Principal Research Scientist with 10 years leading NLP, speech recognition, and multimodal foundation model teams from academic research through 10M+ user production deployment.

## Experience
Principal Research Scientist | Albion Conversational AI | Jun 2022 -- Present
- Directed 14-researcher speech & dialogue group shipping multilingual ASR across 28 languages reducing aggregate WER by 31%.
- Designed reinforcement-learning preference optimization pipeline cutting hallucination rates by 44% on internal safety evals.
- Secured $6.2M Horizon Europe research grant and authored 4 peer-reviewed ACL/EMNLP papers.
- Mentored 6 PhD interns to full-time offers and instituted reproducible experiment tracking across 64 A100 GPUs.

Senior Applied Scientist | Thames Search Engine Ltd | Sep 2019 -- May 2022
- Built dense passage retrieval index scaling to 180M documents at 22ms p95 query latency.
- Replaced rule-based query rewriting with distilled T5 seq2seq model lifting zero-result recovery by 27%.
- Co-designed automated human evaluation guidelines across 120 annotators with 0.84 Cohen's kappa.

Applied Scientist | CamBridge Speech Labs | Jul 2016 -- Aug 2019
- Developed CTC-attention hybrid acoustic models improving noisy telephony WER from 19.4% to 12.1%.
- Shipped C++ quantized inference SDK deployed on 4M embedded automotive head units.

Research Associate | Imperial College London NLP Group | Sep 2014 -- Jun 2016
- Investigated cross-lingual transfer in dependency parsing across 16 Slavic and Romance languages.

## Projects
OpenSpeechBench | [GitHub](https://github.com/erostova/osb) | [Paper](https://aclanthology.org/example) | PyTorch, Kaldi | Jan 2023 -- Dec 2023
- Published standardized streaming ASR robustness benchmark cited 340+ times.

LexiAlign | [GitHub](https://github.com/erostova/lexialign) | Transformers, FAISS | Mar 2021 -- Nov 2021
- Open-sourced bilingual sentence aligner processing 50M parallel pairs in under 4 hours on 4 GPUs.

## Publications
- Rostova et al., "Robust Streaming CTC Decoding under Packet Loss", ACL 2024 | Association for Computational Linguistics | Jul 2024
- Rostova et al., "Distilled Cross-Encoders for Low-Latency Passage Reranking", EMNLP 2022 | ACL Anthology | Dec 2022

## Education
Imperial College London, London, UK
Ph.D. in Natural Language Processing, Jun 2016
University of Edinburgh, Edinburgh, UK
M.Sc. in Artificial Intelligence (Distinction), Sep 2012

## Technical Skills
**Research & ML**: PyTorch, Transformers, Whisper, Kaldi, FAISS, TensorRT, RLHF/DPO
**Engineering**: Python, C++17, Docker, Kubernetes, Slurm, Ray, Linux
""",
}

TECH_JDS = {
    "jd_high_backend_ai": """Senior AI / Backend Systems Engineer
Requirements:
- 3+ years of experience building production Python APIs (FastAPI), REST services, and PostgreSQL databases.
- Hands-on experience with Docker, Kubernetes, CI/CD (GitHub Actions), and AWS cloud deployment.
- Experience developing LLM / RAG pipelines using FAISS, vector search, Hugging Face Transformers, or PyTorch.
- Track record improving latency, reliability, and automated pytest test coverage.
- Nice to have: Redis, Kafka, Terraform, LangGraph.
""",
    "jd_mid_mlops_agent": """AI Platform & Agentic Workflows Engineer
Responsibilities:
- Design and deploy multi-agent workflows with LangGraph, MCP integrations, and structured LLM outputs.
- Build and evaluate RAG pipelines with hybrid BM25 + semantic reranking.
- Manage infrastructure via Terraform, Kubernetes, Docker, CI/CD, and Prometheus monitoring.
- Familiarity with AI coding assistants (Claude Code, Cursor, Codex) and workflow tools (n8n, Zapier).
""",
    "jd_poor_frontend_mobile": """Staff iOS & React Native Mobile Architect
Requirements:
- 6+ years building consumer mobile applications in Swift, SwiftUI, Objective-C, Kotlin, and React Native.
- Deep expertise in Xcode Instruments profiling, CoreData, Push Notifications (APNs), and App Store Connect release pipelines.
- Experience integrating Stripe In-App Purchases, GraphQL Apollo Client, and Figma design systems.
""",
}

FINANCE_JDS = {
    "jd_high_fpa": """Director of Financial Planning & Analysis (FP&A)
Requirements:
- CFA charter or MBA in Finance with 6+ years in corporate FP&A, M&A due diligence (DCF/LBO), and treasury management.
- Expertise building 13-week cash-flow forecasts, operating budgets ($500M+), and GAAP/IFRS variance reporting.
- Proficiency in Excel VBA, SAP S/4HANA, Anaplan, NetSuite, Power BI, and SQL.
""",
    "jd_mid_revops": """Senior Revenue Operations & Strategy Lead
Requirements:
- Build SaaS ARR forecasting models, cohort retention analytics, and board KPI decks using SQL, Power BI, and Excel.
- Collaborate with GTM leadership using Salesforce, HubSpot, Stripe billing metrics, and Python automation.
- Nice to have: Snowflake, dbt, Tableau.
""",
    "jd_poor_frontend_mobile": TECH_JDS["jd_poor_frontend_mobile"],
}


def load_corpus_resumes() -> dict[str, str]:
    """Return the 12 synthetic archetypes + latest stored user resume (13 total)."""
    resumes = dict(SYNTHETIC_RESUMES)
    prof = REPO / "data" / "profile.sqlite3"
    if prof.exists():
        try:
            with contextlib.closing(sqlite3.connect(prof)) as con:
                row = con.execute(
                    "SELECT id, resume_text FROM applications ORDER BY updated_at DESC LIMIT 1"
                ).fetchone()
            if row and row[1] and len(row[1]) > 300:
                resumes[f"13_latest_user_app{row[0]}"] = row[1]
                return resumes
        except Exception:
            pass
    runs = REPO / "data" / "artifacts" / "runs.sqlite3"
    if runs.exists():
        try:
            with contextlib.closing(sqlite3.connect(runs)) as con:
                rows = con.execute(
                    "SELECT session, result_json FROM runs WHERE status='done' ORDER BY updated_at DESC LIMIT 10"
                ).fetchall()
            for sess, rj in rows:
                if not rj:
                    continue
                md = (json.loads(rj).get("optimized_resume") or "").strip()
                if len(md) > 400:
                    resumes[f"13_latest_user_{str(sess)[:8]}"] = md
                    return resumes
        except Exception:
            pass
    return resumes


def audit_pdf_geometry(pdf_path: str) -> dict:
    """Measure PDF page counts and margin overflows using pdfplumber."""
    info = {
        "pages": 0,
        "max_x1": 0.0,
        "page_width": 0.0,
        "max_bottom": 0.0,
        "page_height": 0.0,
        "right_margin_overflows": [],
        "sheet_edge_overflows": [],
        "bottom_margin_overflows": [],
        "bottom_sheet_overflows": [],
    }
    if not pdf_path or not Path(pdf_path).exists():
        return info
    with pdfplumber.open(pdf_path) as doc:
        info["pages"] = len(doc.pages)
        for pidx, page in enumerate(doc.pages, 1):
            w_pt = float(page.width)
            h_pt = float(page.height)
            info["page_width"] = max(info["page_width"], w_pt)
            info["page_height"] = max(info["page_height"], h_pt)
            for w in page.extract_words(extra_attrs=["size"]):
                x1 = float(w["x1"])
                bot = float(w["bottom"])
                info["max_x1"] = max(info["max_x1"], x1)
                info["max_bottom"] = max(info["max_bottom"], bot)
                if x1 > 585.0:
                    info["right_margin_overflows"].append((pidx, w["text"], round(x1, 1)))
                if x1 > w_pt + 0.5:
                    info["sheet_edge_overflows"].append((pidx, w["text"], round(x1, 1)))
                if bot > 763.2:
                    info["bottom_margin_overflows"].append((pidx, w["text"], round(bot, 1)))
                if bot > h_pt - 2.0:
                    info["bottom_sheet_overflows"].append((pidx, w["text"], round(bot, 1)))
    return info
