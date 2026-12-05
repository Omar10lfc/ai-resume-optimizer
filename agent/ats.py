"""ATS keyword engine: extraction, matching, stemming, tiers, and scoring."""
import re
from collections import Counter

from .helpers import _safe_truncate

# ==========================================
# Stopwords & Low-Signal Terms
# ==========================================

_STOPWORDS = {
    "a", "an", "the", "and", "or", "but", "in", "on", "at", "to", "for", "of",
    "with", "by", "from", "is", "are", "was", "were", "be", "been", "being",
    "have", "has", "had", "do", "does", "did", "will", "would", "could", "should",
    "may", "might", "can", "shall", "not", "no", "nor", "so", "as", "if", "then",
    "than", "too", "very", "just", "about", "above", "after", "again", "all",
    "also", "am", "any", "because", "before", "between", "both", "each", "few",
    "get", "got", "here", "how", "into", "it", "its", "more", "most", "must",
    "my", "new", "now", "only", "other", "our", "out", "over", "own", "same",
    "she", "he", "they", "them", "their", "this", "that", "these", "those",
    "through", "under", "until", "up", "us", "we", "what", "when", "where",
    "which", "while", "who", "whom", "why", "you", "your", "such", "well",
    "work", "working", "ability", "experience", "strong", "including", "within",
    "using", "used", "use", "based", "skills", "role", "team", "etc", "ie",
    "eg", "across", "per", "via", "re", "like", "make", "sure", "good", "great",
    "looking", "join", "help", "need", "want", "know", "take", "come", "see",
    "think", "look", "give", "day", "year", "way", "part", "even", "back",
    "still", "find", "long", "provide", "high", "right", "build", "key",
    "ideal", "candidate", "requirements", "qualifications", "responsibilities",
    "about", "company", "position", "job", "apply", "application", "will",
    "plus", "bonus", "preferred", "required", "minimum", "years",
    "seeking", "talented", "responsible", "applying", "latest", "practical",
    "technical", "techniques", "libraries", "possess", "necessarily", "below",
    "equivalent", "backed", "proficiency", "proven", "record", "demonstrated",
    "exercise", "judgment", "solving", "complex", "challenges", "function",
    "influential", "member", "highly", "integrated", "composed", "hands-on",
    "non-technical", "equal", "opportunity", "employer", "value", "ethics",
    "dedication", "sustainability", "safeguarding", "respect", "inclusion",
    "interested", "dedicated", "impactful", "projects", "welcome", "applications",
    "qualified", "candidates", "regardless", "background", "areas", "subject",
    "industrial", "fluency", "modern", "environments", "production", "capable",
    "passionate", "driven", "impact", "enterprise", "multiple", "domains",
    "research", "development", "degree", "stem", "master", "successful",
    "many", "maintain", "maintaining", "supporting", "deploying",
    "hands", "proven", "track", "record", "prefer", "preferably",
    "adopting", "ensure", "ensuring", "helping", "includingbut", "etc.",
    "you'll", "we're", "joinus", "hiring", "applynow",
    "implement", "implementing", "contribute", "contributing",
    "collaborate", "collaborating", "enhance", "enhancing",
    "provide", "providing", "configure", "configuring",
    "optimize", "optimizing", "intelligent", "stay", "staying",
    "familiarity", "understanding", "knowledge", "foundation",
    "concepts", "trends", "productivity", "tooling", "documentation",
    "major", "graduation", "grads", "emerging", "current", "senior",
    # Action verbs and verb forms (not skills)
    # Live-run evidence (Nov 7 2026, FortyGuard AI Automation Intern post):
    # 'interact', 'understand', 'built', 'efficiently', 'internal',
    # 'someone' fed the top-20 from prose. None can be resume keywords.
    "interact", "interacts", "interacting", "interaction", "interactions",
    "understand", "understands", "understood", "realize", "realize",
    "learn", "learning", "loves", "love",
    "help", "helps", "helping", "sounds",
    "efficient", "efficiently", "efficiency",
    "someone", "anyone", "everyone", "internal", "minimum",
    "minute", "minutes", "short", "shorter", "form",
    "built", "building", "builds", "sound", "sounding",
    "similar", "hear", "hearing", "heard",
    "translate", "translating", "translates", "translation",
    "prepare", "preparing", "prepared", "preparation",
    "present", "presenting", "presents", "presentation", "presentations",
    "turn", "turning", "turned",
    "shape", "shaping", "shaped",
    "deliver", "delivering", "delivered", "delivery",
    "streamline", "streamlining", "streamlined",
    "drive", "driving", "driven",
    "solve", "solving", "solved",
    "gather", "gathering", "conduct", "conducting",
    "communicate", "communicating", "communication",
    "participate", "participating", "participation",
    "assist", "assisting",
    "document", "documenting", "documents",
    "develop", "develops", "developing", "developed",
    # Corporate, stakeholder, and process filler
    "stakeholder", "stakeholders",
    "organization", "organizations", "organizational",
    "decision", "decisions",
    "insight", "insights",
    "business", "businesses",
    "solution", "solutions",
    "initiative", "initiatives", "priority", "priorities",
    "meeting", "meetings", "client", "clients", "customer", "customers",
    "practice", "practices", "approach", "approaches",
    "strategy", "strategies", "strategic",
    "operational", "operation", "operations", "operate", "operating", "operated",
    "technology", "technologies",
    # Generic artifacts, models, and data nouns (standalones)
    "dataset", "datasets",
    "model", "models",
    "finding", "findings", "experiment", "experiments",
    # Candidate level, seniority, job titles, education, and degree descriptors
    "fresh", "graduate", "graduates", "undergraduate", "undergraduates",
    "bachelor", "bachelor's", "bachelors", "academic", "student", "students",
    "intern", "interns", "internship", "internships", "entry-level", "mid-level",
    "junior", "staff", "principal", "lead", "leads", "leading",
    "associate", "head", "chief", "vp", "president",
    "director", "directors", "manager", "managers", "managing", "executive", "executives",
    "architect", "architects", "engineer", "engineers", "developer", "developers",
    "scientist", "scientists", "analyst", "analysts", "specialist", "specialists",
    "consultant", "consultants", "coordinator", "coordinators",
    "administrator", "administrators", "officer", "officers",
    "designer", "designers", "researcher", "researchers", "practitioner", "practitioners",
    # Generic qualifier/audience/proficiency words that are not skills
    "native", "consumer", "consumers", "expertise", "expert", "experts", "nice",
    # Adjectives and adverbs common in JD boilerplate
    "scalable", "actionable", "digital", "effectively", "collaborative", "structured",
    "elsewhere", "around", "along", "eager", "fit", "sits", "intersection",
    "premium", "headcount", "applicant", "applicants",
    # Location words
    "riyadh", "cairo", "egypt", "saudi", "arabia", "remote", "hybrid", "onsite",
    # Dates, timelines, and application logistics. Live-run evidence (Nov 5
    # 2026, trace 520188c7): 'january', 'basic', 'start', 'date', 'duration'
    # all scored as keywords while real terms missed — none of these can be
    # resume content, so they are stopped outright.
    "january", "february", "march", "april", "june", "july", "august",
    "september", "october", "november", "december",
    "jan", "feb", "mar", "apr", "jun", "jul", "aug", "sep", "sept", "oct",
    "nov", "dec",
    "start", "starting", "starts", "begin", "begins", "beginning",
    "date", "dates", "duration", "timeline", "timing", "deadline",
    "immediately", "immediate", "flexibility", "flexible", "availability",
    "available", "commence", "commencing", "commencement", "ongoing",
    "eligible", "eligibility", "relocate", "relocation", "relocating",
    "visa", "sponsorship", "stipend", "salary", "compensation", "benefits",
    "perks", "weekday", "weekdays", "weekly", "monthly", "hours",
    # Posting-header fields. Live-run evidence (Nov 7 2026, traces
    # 01a1b4cb/09cf51fc, FortyGuard AI Automation Intern post): a tiny
    # scraped JD carried a plain-text header block ("Location: Remote /
    # Duration: 3-6 months / Type: Paid internship / which enables ...") -
    # 5 of the 20 weighted keywords became words no resume can contain.
    "location", "locations", "month", "months", "paid", "unpaid",
    "type", "types", "enable", "enables", "enabling", "empower",
    "empowers", "empowering", "responsibilities", "requirements",
    "requirement", "qualifications", "qualification", "expectations",
    "discipline", "disciplines",
    # Generic qualifier/noise adjectives carrying no signal
    "basic", "basics", "general", "generally", "typical", "typically",
    "various", "certain", "relevant", "respective", "powered", "focused",
    "specialized", "experienced", "solid", "deep",
}

# Deal-breaker terms (adapted from the MIT ai-job-search fit framework):
# hard-requirement terms the posting may name ("Visa sponsorship",
# "security clearance"). They are NOT scored into the percentage (the resume
# expresses them in boilerplate differently - see _STOPWORDS); instead they
# are surfaced in the ATS report as an honest advisory gap when the resume
# does not address them. Advisory only, like everything else: never vetoes.
#
# The bare word "visa" is also a company name (Visa Inc.), so its pattern
# requires immigration context; the other terms are unambiguous.
_DEAL_BREAKER_PATTERNS = {
    "visa": re.compile(
        r"\b(?:"
        r"visas?\s+(?:sponsorship|support|status|application|transfer|stamp|"
        r"requirements?|assistance|permit|processing|holder|category|type|number)"
        r"|(?:work|employment|h-?1b|h-?2b|f-?1|j-?1|student|immigration|entry|"
        r"residence|business)\s+visas?"
        r"|(?:requires?|required|obtain|valid|without|needs?|needed)\s+"
        r"(?:a\s+)?visas?"
        r"|(?:sponsors?|sponsoring|sponsored)\s+(?:a\s+|work\s+)?visas?"
        r")\b",
        re.IGNORECASE,
    ),
    "sponsorship": re.compile(r"\bsponsorship\b", re.IGNORECASE),
    "security clearance": re.compile(r"\bsecurity\s+clearance\b", re.IGNORECASE),
}


def _deal_breaker_hits(job_text: str, resume_lower: str) -> list[dict]:
    """Terms the posting names and the resume does not address (see above).

    "visa" is context-aware: a posting at Visa (the payments company) is not
    an immigration requirement.
    """
    hits = []
    for term, pattern in sorted(_DEAL_BREAKER_PATTERNS.items()):
        if pattern.search(job_text or "") and not pattern.search(resume_lower or ""):
            hits.append({"keyword": term})
    return hits


_LOW_SIGNAL_TERMS = {
    "support", "engineering", "teams", "computer", "coding", "testing",
    "frameworks", "automation", "workflows", "platforms", "systems",
    "solutions", "services", "processes", "tools", "technologies",
    "assistants", "pipelines", "code", "design", "engineers",
    "integrations", "configurations", "environments", "ides",
    "scheduling", "planning", "tracking",
    "platform", "servers",
}


def _extract_company_names(text: str) -> set[str]:
    names = set()
    patterns = [
        r'(?:[Jj]oin|[Aa]t|[Aa]bout)\s+([A-Z][a-zA-Z]+)',
        r'([A-Z][a-zA-Z]+)\s+is an? ',
        # Trailing \b: without it 'develops?' prefix-matched 'development!'
        # ("3+ years of Python development experience" -> 'python' captured as
        # a company name and dropped from the whole ATS vocabulary; probe
        # evidence Nov 10 2026, surfaced via the MR2 requirement table).
        r'([A-Z][a-zA-Z]+)\s+(?:values?|welcomes?|offers?|develops?|builds?)\b',
    ]
    for pat in patterns:
        for match in re.findall(pat, text):
            m_lower = match.lower()
            if m_lower not in _STOPWORDS and m_lower not in _LOW_SIGNAL_TERMS and len(match) >= 3:
                names.add(m_lower)
    # CamelCase brand names (FortyGuard, TempFlow). These are entity noise for
    # a resume ("try adding fortyguard" is useless advice), but genuine
    # CamelCase tech terms (JavaScript, GitHub) must survive — they are
    # protected via the tier lists and the allowlist, checked at call time
    # because the tier constants are defined later in the module.
    for match in _CAMEL_NAME_RE.findall(text):
        m_lower = match.lower()
        if len(match) < 6:
            continue
        if m_lower in _CAMEL_TECH_ALLOW:
            continue
        if m_lower in _TIER1_TOOLS or m_lower in _TIER2_CONCEPTS:
            continue
        if m_lower in _LOW_SIGNAL_TERMS:
            continue
        if m_lower in _COMPOUND_PHRASES or any(
            m_lower == _normalize_phrase_key(p) for p in _COMPOUND_PHRASES
        ):
            continue
        names.add(m_lower)
    return names


# ==========================================
# Compound Phrases & Short Tech Terms
# ==========================================

# CamelCase brand/entity detector (two capitalised segments): FortyGuard,
# TempFlow. One-off names from the posting are not resume content.
_CAMEL_NAME_RE = re.compile(r'\b([A-Z][a-z]+(?:[A-Z][a-z]+)+[A-Za-z]*)\b')

# CamelCase forms that are REAL tech terms and must never be treated as
# companies when they are not in the tier lists above (checked at call time).
# Golden-fixture evidence (Nov 5 2026): 'DevSecOps' was eaten by the brand
# filter (Dev|Sec|Ops camel-shaped, and absent from the tier lists) which
# silently dropped a required ATS keyword.
_CAMEL_TECH_ALLOW = {"mysql", "opencv", "sqlite", "nosql", "github", "gitlab",
                     "devsecops", "devops", "jupyter", "colab", "nodejs",
                     "nextjs", "reactjs", "vuejs", "openai", "agenticai"}

_COMPOUND_PHRASES = [
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "data mining", "data science", "data engineering",
    "reinforcement learning", "transfer learning", "generative ai",
    "large language model", "large language models",
    "neural network", "neural networks", "gradient descent",
    "hyperparameter tuning", "model training", "model inference",
    "model serving", "model deployment", "model monitoring",
    "feature engineering", "feature store", "prompt engineering",
    "fine tuning", "fine-tuning", "retrieval augmented generation",
    "vector database", "embedding model", "attention mechanism",
    "support vector machine",
    "scikit-learn", "scikit learn", "hugging face", "huggingface",
    "data pipeline", "data pipelines", "data warehouse", "data lake",
    "etl pipeline", "stream processing", "batch processing",
    "distributed computing", "distributed systems",
    "cloud-native", "cloud native", "infrastructure as code",
    "container orchestration",
    "ci/cd", "ci cd", "continuous integration", "continuous deployment",
    "full stack", "full-stack", "front end", "front-end",
    "back end", "back-end", "rest api", "restful api",
    "a/b testing", "version control", "code review",
    "test driven development", "agile methodology", "design patterns",
    "microservices architecture", "event driven",
    "vector search", "semantic search", "information retrieval",
]

_SHORT_TECH_TERMS = {
    "ai", "ml", "nlp", "cv", "dl", "aws", "gcp", "sql", "api",
    "r", "go", "c#", "c++", "js", "ts", "ui", "ux", "rag", "llm",
    "etl", "s3", "ec2", "rds", "sqs", "sns", "ecs", "eks",
    "node", "node.js", "jq", "yq", "tf",
}

# Version-qualified terms: "python3.11" -> "python", "node20" -> "node", "react18" -> "react"
_VERSIONED_TERMS = {
    "python3": "python", "python2": "python", "python3.11": "python",
    "python3.12": "python", "python3.10": "python", "python3.9": "python",
    "node20": "node", "node18": "node", "node22": "node",
    "react18": "react", "react17": "react", "react19": "react",
    "angular16": "angular", "angular17": "angular", "angular18": "angular",
    "vue3": "vue", "vue2": "vue",
    "dotnet8": "dotnet", "dotnet7": "dotnet", "dotnet6": "dotnet",
    "java21": "java", "java17": "java", "java11": "java",
}

_SYNONYMS = {
    "k8s": ["kubernetes"], "kubernetes": ["k8s"],
    "aws": ["amazon web services"], "amazon web services": ["aws"],
    "gcp": ["google cloud platform", "google cloud"], "google cloud platform": ["gcp"],
    "azure": ["microsoft azure"], "microsoft azure": ["azure"],
    "nlp": ["natural language processing"], "natural language processing": ["nlp"],
    "cv": ["computer vision"], "computer vision": ["cv"],
    "ml": ["machine learning"], "machine learning": ["ml"],
    "dl": ["deep learning"], "deep learning": ["dl"],
    "llm": ["large language model", "large language models"],
    "large language model": ["llm"], "large language models": ["llm"],
    "rag": ["retrieval augmented generation"], "retrieval augmented generation": ["rag"],
    "svm": ["support vector machine"], "support vector machine": ["svm"],
    "cnn": ["convolutional neural network"], "convolutional neural network": ["cnn"],
    "rnn": ["recurrent neural network"], "recurrent neural network": ["rnn"],
    "gan": ["generative adversarial network"], "generative adversarial network": ["gan"],
    "tf": ["tensorflow"], "tensorflow": ["tf"],
    "pt": ["pytorch"], "pytorch": ["pt"],
    "sklearn": ["scikit-learn", "scikit learn"], "scikit-learn": ["sklearn"],
    "hf": ["hugging face", "huggingface"], "hugging face": ["hf", "huggingface"],
    "ci/cd": [
        "continuous integration", "continuous deployment", "ci cd",
        "github actions", "gitlab ci", "circleci", "jenkins",
        "travis ci", "azure pipelines", "buildkite", "argo cd", "argocd",
    ],
    "continuous integration": [
        "ci/cd", "github actions", "gitlab ci", "circleci",
        "jenkins", "travis ci", "azure pipelines", "buildkite",
    ],
    "continuous deployment": [
        "ci/cd", "github actions", "gitlab ci", "circleci",
        "jenkins", "travis ci", "azure pipelines", "buildkite",
    ],
    "ci cd": [
        "ci/cd", "github actions", "gitlab ci", "circleci",
        "jenkins", "travis ci", "azure pipelines", "buildkite",
    ],
    "iac": ["infrastructure as code"], "infrastructure as code": ["iac", "terraform"],
    "docker": ["containerization", "containers"], "containerization": ["docker"],
    "js": ["javascript"], "javascript": ["js"],
    "ts": ["typescript"], "typescript": ["ts"],
    "python3": ["python"], "python": ["python3"],
    "go": ["golang"], "golang": ["go"],
    "etl": ["extract transform load"],
    "sql": ["structured query language"],
    "postgres": ["postgresql", "postgre sql"],
    "postgresql": ["postgres"],
    "nosql": ["non-relational database", "mongodb", "dynamodb"],
    ".net": ["dotnet", "c#", "asp.net"],
    "dotnet": [".net", "asp.net"],
    "api": ["apis", "rest api", "restful api"],
    "apis": ["api", "rest api", "restful api"],
}


# ==========================================
# Stemmer
# ==========================================

def _simple_stem(word: str) -> str:
    """Lightweight suffix stripper for common English technical morphology."""
    w = word.lower()
    suffixes = [
        ("ization", 4), ("isation", 4), ("izing", 4), ("ising", 4),
        ("ments", 4), ("ment", 4), ("ying", 1), ("ting", 4), ("ning", 4),
        ("ing", 3), ("ness", 4), ("tion", 3), ("sion", 3), ("ious", 4),
        ("ical", 4), ("able", 4), ("ible", 4), ("ful", 3), ("ive", 3),
        ("ous", 3), ("ies", 3), ("ers", 3), ("ors", 3), ("ity", 3),
        ("ly", 2), ("ed", 2), ("es", 2), ("er", 2), ("s", 1),
    ]
    for suffix, min_stem_len in suffixes:
        if w.endswith(suffix) and len(w) - len(suffix) >= min_stem_len:
            stem = w[:-len(suffix)]
            if suffix == "ying":
                return stem + "y"
            return stem
    return w


# ==========================================
# Keyword Tiers
# ==========================================

_TIER1_TOOLS = {
    "python", "java", "scala", "rust", "go", "r", "julia",
    "javascript", "typescript", "c++", "c#", ".net", "dotnet", "sql",
    "pytorch", "tensorflow", "keras", "jax", "scikit-learn", "sklearn",
    "hugging face", "huggingface", "langchain", "llamaindex", "langgraph",
    "xgboost", "lightgbm", "catboost", "optuna",
    "pandas", "numpy", "scipy", "matplotlib", "seaborn", "plotly", "opencv",
    "aws", "gcp", "azure", "sagemaker", "lambda", "ec2", "s3",
    "spark", "pyspark", "hadoop", "kafka", "airflow", "dbt", "snowflake",
    "bigquery", "redshift", "postgresql", "mongodb", "redis", "elasticsearch",
    "docker", "kubernetes", "k8s", "terraform", "ansible",
    "git", "github", "linux", "bash",
    "jenkins", "github actions", "gitlab ci",
    "mlflow", "wandb", "dvc", "kubeflow", "bentoml", "triton",
    "faiss", "pinecone", "weaviate", "chromadb", "qdrant",
    "whisper", "bert", "gpt", "llama", "mistral",
    "tableau", "grafana", "prometheus",
    "fastapi", "flask", "django", "streamlit", "gradio",
}

_TIER2_CONCEPTS = {
    "machine learning", "deep learning", "natural language processing",
    "computer vision", "reinforcement learning", "transfer learning",
    "generative ai", "large language model", "neural network",
    "ci/cd", "continuous integration", "mlops", "devops",
    "data pipeline", "data engineering", "feature engineering",
    "model deployment", "model monitoring", "model serving",
    "prompt engineering", "fine tuning", "fine-tuning",
    "retrieval augmented generation", "rag",
    "distributed computing", "microservices",
    "rest api", "restful api", "api", "apis", "cloud", "monitoring",
    "etl", "data warehouse", "data lake",
    "vector database", "semantic search",
    "infrastructure as code", "containerization",
    "agile", "scrum",
}


def _classify_keyword_tier(keyword: str) -> int:
    from .tool_claims import matching_tools

    kw = keyword.lower()
    if kw in _TIER1_TOOLS or _is_alnum_tool_token(kw) or bool(matching_tools(kw)):
        return 3
    if kw in _TIER2_CONCEPTS:
        return 2
    return 1


# ==========================================
# Matching Helpers
# ==========================================

def _normalize_phrase_key(phrase: str) -> str:
    return re.sub(r'[\s/\-_]+', '', phrase.lower())


def freq_ok(tokens: list[str], term: str, min_count: int = 4) -> bool:
    return tokens.count(term) >= min_count


def _boundary_contains(keyword: str, text_lower: str) -> bool:
    if " " in keyword:
        return keyword in text_lower
    pattern = r'(?<![a-z0-9])' + re.escape(keyword) + r'(?![a-z0-9])'
    return re.search(pattern, text_lower) is not None


def _keyword_found_in_text(keyword: str, text_lower: str) -> tuple[bool, str]:
    if _boundary_contains(keyword, text_lower):
        return True, "exact"
    synonyms = _SYNONYMS.get(keyword, [])
    for syn in synonyms:
        if _boundary_contains(syn, text_lower):
            return True, "synonym"
    if (' ' not in keyword and '/' not in keyword and '-' not in keyword
            and not any(c.isdigit() for c in keyword)):
        kw_stem = _simple_stem(keyword)
        if len(kw_stem) >= 3:
            words_in_text = re.findall(r'[a-zA-Z0-9#+/.:_-]{2,}', text_lower)
            for word in words_in_text:
                # Sentence punctuation rides along in the token class above
                # ("workflows."), so normalize the same way _extract_keywords
                # does before stemming. Without this, a period at the end of
                # a sentence hides a real keyword match.
                normalized = word.strip('.-/:')
                if _simple_stem(normalized) == kw_stem and normalized != keyword:
                    return True, "stem"
    return False, ""


def _suggest_section(keyword: str) -> str:
    kw = keyword.lower()
    if kw in _TIER1_TOOLS:
        return "Skills"
    if kw in _TIER2_CONCEPTS:
        if any(x in kw for x in ["pipeline", "deployment", "monitoring", "serving"]):
            return "Experience or Projects"
        return "Skills or Summary"
    if any(x in kw for x in ["cloud", "aws", "gcp", "azure", "docker", "kubernetes",
                               "infrastructure", "ci/cd", "terraform"]):
        return "Cloud & MLOps skills"
    return "Skills or Experience"


# ==========================================
# JD Section Hygiene (boilerplate stripping)
# ==========================================

# Headings whose content never yields resume keywords: perks/compensation,
# legal/EEO, application logistics. Matches markdown ("## Benefits:"),
# bold-label ("**What we offer**"), and colon-plain ("Benefits:") styles.
_BOILERPLATE_HEADING_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?\s*"
    r"(?:what\s+(?:we\s+offer|'?s\s+in\s+it\s+for\s+you|you.?ll\s+(?:get|gain))|"
    r"perks?|benefits?|pay\s*(?:&|and)?\s*benefits|compensation|salary|"
    r"why\s+(?:us|join(?:\s+us)?|you|work\s+with\s+us)|about\s+us|who\s+we\s+are|"
    r"equal\s+opp(?:ortunity)?|e\.?e\.?o\.?|diversity|inclusion\s+\(?.*\)?$|"
    r"how\s+to\s+apply|application\s+(?:process|instructions|details)|"
    r"apply\s+now|to\s+apply|our\s+values|selection\s+process|hiring\s+process)"
    r"\b.*?:?\s*(?:\*\*)?\s*(?:#+)?\s*$",
    re.IGNORECASE,
)

# Headings that DO carry requirement/qualification content — they end any
# active skip even if they also contain a boilerplate word ("Requirements &
# Compensation" resolves to content).
_CONTENT_HEADING_RE = re.compile(
    r"^\s*(?:#+\s*)?(?:\*\*)?\s*"
    r"(?:requirements|qualifications|responsibilities|duties|"
    r"who\s+you\s+are|what\s+you.?ll\s+do|what\s+(?:we.?re\s+looking\s+for|"
    r"you.?ll\s+be\s+doing|you.?re\s+going\s+to\s+do)|"
    r"your\s+(?:role|responsibilities)|the\s+role|job\s+description|"
    r"about\s+the\s+role|description|overview|skills|"
    r"nice\s+to\s+have|preferred|bonus|must[- ]haves?)\b",
    re.IGNORECASE,
)


def _strip_boilerplate_sections(text: str) -> str:
    """Drops the *content* of perk/legal/application-logistics sections.

    Extraction scans the whole posting, so 'Free snacks' or 'Send your CV to'
    otherwise become scored keywords (live-run evidence, Nov 5 2026: 'tools',
    'basic' entering via such sections). A heading-less JD passes through
    untouched; skipped blocks end at the next recognized heading or after two
    consecutive blank lines. If stripping removes over 75% of the text, the
    original text wins (protects against a heading regex going wide).
    """
    lines = text.splitlines()
    if not any(_BOILERPLATE_HEADING_RE.match(line.strip()) for line in lines):
        return text

    kept: list[str] = []
    skipping = False
    blanks = 0
    removed_chars = 0
    for line in lines:
        stripped = line.strip()
        if not stripped:
            blanks += 1
            if skipping and blanks >= 2:
                skipping = False  # paragraph-block separator ends the section
            if not skipping:
                kept.append(line)
            continue
        blanks = 0
        content_heading = _CONTENT_HEADING_RE.match(stripped)
        if content_heading or _BOILERPLATE_HEADING_RE.match(stripped):
            skipping = bool(_BOILERPLATE_HEADING_RE.match(stripped)) and content_heading is None
            if not skipping:
                kept.append(line)
            continue
        if not skipping:
            kept.append(line)
        else:
            removed_chars += len(stripped)

    stripped_text = "\n".join(kept)
    if removed_chars == 0 or not re.search(r"[a-zA-Z]", stripped_text) \
            or len(stripped_text) < 0.25 * len(text):
        return text
    return stripped_text


# ==========================================
# Keyword Extraction
# ==========================================

def _extract_keywords(text: str, top_n: int = 20) -> list[str]:
    # Normalize literal \r, \n, \t escapes if text is passed with raw escape sequences
    text = text.replace('\\r', ' ').replace('\\n', ' ').replace('\\t', ' ')
    # Drop perk/legal/application-logistics sections before counting tokens
    text = _strip_boilerplate_sections(text)
    # Strip URLs so website links or domains never become keywords
    text_no_urls = re.sub(r'https?://\S+|www\.\S+', ' ', text)
    text_lower = text_no_urls.lower()
    company_names = _extract_company_names(text_no_urls)

    found_compounds = []
    seen_phrases = set()
    for phrase in _COMPOUND_PHRASES:
        if phrase in text_lower and _normalize_phrase_key(phrase) not in seen_phrases:
            found_compounds.append(phrase)
            seen_phrases.add(_normalize_phrase_key(phrase))

    compound_words = set()
    for phrase in found_compounds:
        compound_words.update(re.findall(r'[a-z]+', phrase))

    tokens = re.findall(r'[a-zA-Z0-9#+/.:-]{2,}', text_lower)
    tokens = [
        t.strip('.-/:') for t in tokens
        if t.strip('.-/:')
        and any(c.isalpha() for c in t.strip('.-/:'))
        and not _NON_TOOL_ALNUM_RE.match(t.strip('.-/:'))
    ]
    tokens = [t for t in tokens if not t.startswith("http") and "://" not in t and not t.startswith("www.")]

    # Detect version-qualified terms (python3.11, node20, react18) and map to base form
    versioned_keywords = []
    for token in tokens:
        if token in _VERSIONED_TERMS:
            base = _VERSIONED_TERMS[token]
            if base not in versioned_keywords:
                versioned_keywords.append(base)

    found_special = []
    if re.search(r'(?<![a-z0-9])\.net(?![a-z0-9])', text_lower) or re.search(r'(?<![a-z0-9])dotnet(?![a-z0-9])', text_lower):
        if _normalize_phrase_key(".net") not in seen_phrases:
            found_special.append(".net")
            seen_phrases.add(_normalize_phrase_key(".net"))

    _compound_keys = {_normalize_phrase_key(p) for p in _COMPOUND_PHRASES}

    meaningful = [
        t for t in tokens
        if t not in _STOPWORDS
        and t not in compound_words
        and t not in company_names
        and _normalize_phrase_key(t) not in seen_phrases
        and ("-" not in t or t in _SHORT_TECH_TERMS
             or _normalize_phrase_key(t) in _compound_keys)
        and (len(t) >= 3 or t in _SHORT_TECH_TERMS or _is_alnum_tool_token(t))
        and (t not in _LOW_SIGNAL_TERMS or freq_ok(tokens, t))
    ]

    freq = Counter(meaningful)

    from .tool_claims import matching_tools

    def _is_tool_token(kw: str) -> bool:
        return kw in _TIER1_TOOLS or _is_alnum_tool_token(kw) or bool(matching_tools(kw))

    tier1_singles = [kw for kw, _ in freq.most_common() if _is_tool_token(kw)]
    tier2_singles = [kw for kw, _ in freq.most_common() if kw in _TIER2_CONCEPTS and not _is_tool_token(kw)]
    other_singles = [kw for kw, _ in freq.most_common() if not _is_tool_token(kw) and kw not in _TIER2_CONCEPTS]

    raw_candidates = found_compounds + found_special + versioned_keywords + tier1_singles + tier2_singles + other_singles

    deduped = []
    seen = set()
    for kw in raw_candidates:
        norm = _normalize_phrase_key(kw)
        if norm not in seen:
            seen.add(norm)
            deduped.append(kw)

    return deduped[:top_n]


# ==========================================
# Job Brief (for fast LLM calls)
# ==========================================

def _job_brief(job_text: str, max_chars: int = 400) -> str:
    keywords = _extract_keywords(job_text, top_n=12)
    return (
        f"Role context: {_safe_truncate(job_text, max_chars, 'Job context')}\n"
        f"Key requirements/keywords: {', '.join(keywords)}"
    )


# ==========================================
# Main ATS Scoring
# ==========================================

_MD_LINK_TARGET_RE = re.compile(r'!?\[([^\]]*)\]\([^)]*\)')


def _flatten_link_targets(text: str) -> str:
    """Collapse markdown links to their visible label text (URL dropped).

    External ATS parsers extract only label text from a rendered PDF's
    text layer; a URL lives in the link target, not the reading flow.
    Used so internal keyword scoring matches parser-visible semantics.
    """
    if not text:
        return ""
    return _MD_LINK_TARGET_RE.sub(r'\1', text)


_NON_TOOL_ALNUM_RE = re.compile(
    r'^(?:\d+(?:st|nd|rd|th|x|h|hr|hrs|k|m|b|yr|yrs|wk|wks|mo|mos|am|pm)|q[1-4]|h[12])$'
)


def _is_alnum_tool_token(token: str) -> bool:
    """True for specific alphanumeric tool/tech tokens (e.g. n8n, s3, k3s, v8, oauth2)."""
    return (
        len(token) >= 2
        and any(c.isalpha() for c in token)
        and any(c.isdigit() for c in token)
        and not _NON_TOOL_ALNUM_RE.match(token)
    )


def compute_ats_match(job_text: str, resume_text: str,
                      semantic_matches: set[str] | None = None) -> dict:
    semantic_matches = semantic_matches or set()
    job_keywords = _extract_keywords(job_text, top_n=20)
    # Link-target alignment with external parsers (audit): Workday /
    # Greenhouse / Lever extract only link LABEL text from a rendered PDF -
    # the URL target is not in the text layer. Internal scoring used the
    # raw markdown where URLs were visible text, silently awarding keyword
    # credit (e.g. 'github') that an external parser would not see. Flatten
    # [label](url) to the label before matching so internal and external
    # semantics agree.
    resume_clean = (resume_text.replace('\r', ' ').replace('\n', ' ')
                    .replace('\t', ' ')
                    .replace('\\r', ' ').replace('\\n', ' ').replace('\\t', ' '))
    resume_lower = _flatten_link_targets(resume_clean).lower()

    matched_stems = set()
    for kw in job_keywords:
        if len(re.findall(r'[a-z0-9]+', kw)) > 1:
            for word in re.findall(r'[a-z0-9]+', kw):
                matched_stems.add(_simple_stem(word))

    # Deal-breakers (see _DEAL_BREAKER_PATTERNS): terms the posting names and
    # the resume does not address - advisory rows in the report.
    deal_breakers = _deal_breaker_hits(job_text, resume_lower)
    from .match import extract_optional_only_terms
    optional_only_terms = extract_optional_only_terms(job_text)

    results = []
    seen_stems = set()

    for kw in job_keywords:
        if len(re.findall(r'[a-z0-9]+', kw)) == 1:
            stem = _simple_stem(kw)
            if stem in seen_stems:
                continue
            seen_stems.add(stem)

        found, method = _keyword_found_in_text(kw, resume_lower)
        if not found and kw.lower() in semantic_matches:
            found, method = True, "semantic"
        tier = _classify_keyword_tier(kw)
        tier_label = {3: "Tool", 2: "Concept", 1: "General"}[tier]
        weight = 1 if kw.lower() in optional_only_terms else tier

        results.append({
            "keyword": kw,
            "found": found,
            "method": method,
            "tier": tier,
            "tier_label": tier_label,
            "weight": weight,
            "status": "+" if found else "-"
        })

    return _format_ats_result(results, deal_breakers)


def _format_ats_result(results: list[dict],
                       deal_breakers: list[dict] | None = None) -> dict:
    """Calculates weighted scores, breakdown, and markdown summary from keyword match results."""
    deal_breakers = deal_breakers or []
    total_weight = sum(r["weight"] for r in results)
    earned_weight = sum(r["weight"] for r in results if r["found"])
    percentage = round((earned_weight / total_weight * 100), 1) if total_weight > 0 else 0

    match_count = sum(1 for r in results if r["found"])
    total = len(results)

    lines = [f"## ATS Keyword Match: {percentage}% (weighted)"]
    lines.append(f"*{match_count} of {total} keywords found - weighted by importance*")
    lines.append("")

    found_keywords = sorted(
        [r for r in results if r["found"]],
        key=lambda r: r["tier"], reverse=True
    )
    missing_keywords = sorted(
        [r for r in results if not r["found"]],
        key=lambda r: r["tier"], reverse=True
    )

    if found_keywords:
        lines.append("### Found in Resume")
        for tier, tier_name in ((3, "Tools"), (2, "Concepts"), (1, "General")):
            kws = [r["keyword"] for r in found_keywords if r["tier"] == tier]
            if kws:
                lines.append(f"- **{tier_name}:** {', '.join(f'`{k}`' for k in kws)}")
        semantic_count = sum(1 for r in found_keywords if r["method"] == "semantic")
        if semantic_count:
            lines.append(f"*{semantic_count} keyword(s) matched semantically - your resume expresses them in different words.*")
        lines.append("")

    if missing_keywords:
        lines.append("### Missing from Resume")
        for r in missing_keywords:
            suggestion = _suggest_section(r["keyword"])
            lines.append(f"- `{r['keyword']}` - *try adding to: {suggestion}*")
        lines.append("")

    if deal_breakers:
        lines.append("### Deal-breakers")
        for r in deal_breakers:
            lines.append(
                f"- `{r['keyword']}` - the posting names this as a requirement; "
                "not addressed in the resume. Decide if the gap matters to you.")
        lines.append("")

    if percentage >= 80:
        lines.append("> **Strong match** - your resume covers most key terms.")
    elif percentage >= 50:
        lines.append("> **Moderate match** - consider adding the missing keywords where truthful.")
    else:
        lines.append("> **Low match** - significant keyword gaps. Review the missing terms carefully.")

    lines.append("")
    lines.append("---")
    lines.append(f"*Scoring: {earned_weight}/{total_weight} weighted points "
                 f"(tools x3, concepts x2, general x1)*")

    return {
        "keywords": results,
        "match_count": match_count,
        "total": total,
        "percentage": percentage,
        "weighted_earned": earned_weight,
        "weighted_total": total_weight,
        "deal_breakers": deal_breakers,
        "formatted": "\n".join(lines)
    }


def apply_semantic_matches(result: dict, semantic_matches: set[str]) -> dict:
    """Updates ATS match results in-place with newly verified semantic matches,
    re-scoring immediately without re-extracting keywords or re-scanning the resume."""
    if not semantic_matches:
        return result
    updated_results = []
    for r in result.get("keywords", []):
        item = dict(r)
        if not item["found"] and item["keyword"].lower() in semantic_matches:
            item["found"] = True
            item["method"] = "semantic"
            item["status"] = "+"
        updated_results.append(item)
    return _format_ats_result(updated_results)
