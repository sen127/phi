import os
import subprocess
from typing import Optional
from fastapi import FastAPI, Header, HTTPException, Request
from pydantic import BaseModel
import sys

# Add core/src to path
sys.path.append(os.path.dirname(os.path.abspath(__file__)))
from ask_phi import query_phi

app = FastAPI(title="Phoenix API")

PHOENIX_API_KEY = os.getenv("PHOENIX_API_KEY")

if not PHOENIX_API_KEY:
    print("WARNING: PHOENIX_API_KEY not set. Running without API key protection.")

def verify_api_key(x_api_key: Optional[str] = Header(None)):
    if PHOENIX_API_KEY and x_api_key != PHOENIX_API_KEY:
        raise HTTPException(status_code=401, detail="Invalid API Key")

class AskRequest(BaseModel):
    query: str
    copilot: str = "auto"
    k: int = 8
    model: str = "phi"
    debug: bool = False
    retrieval: str = "auto"
    level: Optional[int] = None
    source_group: Optional[str] = None
    mode: str = "explain" # explain, code, compute, auto, world

class ToolRunRequest(BaseModel):
    tool: str
    inputs: dict

@app.get("/health")
async def health():
    ollama_reachable = False
    try:
        subprocess.run(["ollama", "list"], capture_output=True, check=True)
        ollama_reachable = True
    except Exception:
        pass
        
    return {
        "status": "ok",
        "service": "phi-world-api",
        "ollama_reachable": ollama_reachable
    }

@app.post("/tools/run")
async def run_tool_endpoint(request: ToolRunRequest, x_api_key: Optional[str] = Header(None)):
    verify_api_key(x_api_key)
    
    tools_path = os.path.join(os.path.dirname(os.path.abspath(__file__)), '..', 'tools')
    if tools_path not in sys.path:
        sys.path.append(tools_path)
        
    import runner
    try:
        result = runner.run_tool(request.tool, request.inputs)
        return result
    except Exception as e:
        raise HTTPException(status_code=400, detail=str(e))

@app.post("/ask")
async def ask_post(request: AskRequest, x_api_key: Optional[str] = Header(None)):
    verify_api_key(x_api_key)
    result = query_phi(request.query, request.copilot, request.k, request.model, request.retrieval, request.level, request.source_group, request.mode)
    if not request.debug:
        result.pop("raw_sources", None)
    return result

@app.get("/ask")
async def ask_get(q: str, copilot: str = "auto", k: int = 8, model: str = "phi", debug: bool = False, retrieval: str = "auto", level: Optional[int] = None, source_group: Optional[str] = None, mode: str = "explain", x_api_key: Optional[str] = Header(None)):
    verify_api_key(x_api_key)
    result = query_phi(q, copilot, k, model, retrieval, level, source_group, mode)
    if not debug:
        result.pop("raw_sources", None)
    return result

if __name__ == "__main__":
    import uvicorn
    uvicorn.run(app, host="0.0.0.0", port=8000)
