
from fastapi import FastAPI
from fastapi.middleware.cors import CORSMiddleware
from datetime import datetime, timezone

app = FastAPI(title="ETH Quant Pro API", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

@app.get("/")
def home():
    return {
        "name": "ETH Quant Pro",
        "status": "online",
        "engine": "V1.1 integration pending"
    }

@app.get("/api/status")
def status():
    return {
        "status": "online",
        "engine_ready": False,
        "message": "Waiting for V1.1 engine integration",
        "time": datetime.now(timezone.utc).isoformat()
    }

@app.get("/api/backtest")
def backtest():
    return {
        "status": "not_run",
        "message": "No verified backtest result loaded"
    }

@app.get("/api/signals")
def signals():
    return {
        "status": "not_loaded",
        "signals": []
    }
