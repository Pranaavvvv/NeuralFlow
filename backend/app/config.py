import os

from dotenv import load_dotenv

# Load environment variables from backend/.env
env_path = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), ".env")
load_dotenv(env_path)

REDIS_URL = os.getenv("REDIS_URL", "redis://localhost:6379/0")

# Any OpenAI-compatible endpoint works (OpenRouter by default). With no key the pipeline
# still runs end to end: intent detection and the report fall back to deterministic logic.
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
LLM_BASE_URL = os.getenv("LLM_BASE_URL", "https://openrouter.ai/api/v1")
LLM_MODEL = os.getenv("LLM_MODEL", "openai/gpt-oss-120b:free")
LLM_TIMEOUT_S = float(os.getenv("LLM_TIMEOUT_S", "60"))

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
EXAMPLES_DIR = os.getenv("EXAMPLES_DIR", os.path.join(PROJECT_ROOT, "examples"))
DATA_ROOT = os.getenv("DATA_ROOT", os.path.join(PROJECT_ROOT, "backend", "data"))
DB_PATH = os.getenv("DB_PATH", os.path.join(DATA_ROOT, "neuralflow.db"))

# AutoML budgets
OPTUNA_TRIALS = int(os.getenv("OPTUNA_TRIALS", "25"))
TUNE_TOP_K = int(os.getenv("TUNE_TOP_K", "2"))
TIME_BUDGET_S = float(os.getenv("TIME_BUDGET_S", "900"))
MAX_UPLOAD_MB = int(os.getenv("MAX_UPLOAD_MB", "100"))
MAX_GENERATION_ATTEMPTS = int(os.getenv("MAX_GENERATION_ATTEMPTS", "3"))
CODEGEN_TIMEOUT_S = int(os.getenv("CODEGEN_TIMEOUT_S", "60"))
FEATURE_ENGINEERING = os.getenv("FEATURE_ENGINEERING", "1") not in ("0", "false", "False")
ENSEMBLES = os.getenv("ENSEMBLES", "1") not in ("0", "false", "False")
MAX_SERVED_ROWS_LOGGED = int(os.getenv("MAX_SERVED_ROWS_LOGGED", "50000"))

CORS_ORIGINS = [o.strip() for o in os.getenv("CORS_ORIGINS", "http://localhost:3000").split(",") if o.strip()]

LOG_LEVEL = os.getenv("LOG_LEVEL", "INFO")
