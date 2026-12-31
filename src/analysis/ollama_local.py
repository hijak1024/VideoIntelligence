"""Reusable local-only Ollama JSON transport; no SDK, pulls, or proxy use."""
import json
import hashlib
import time
import urllib.request
import urllib.error

class OllamaError(RuntimeError):
    def __init__(self, category, detail, retryable=False, **diagnostic):
        self.category=category
        self.retryable=retryable
        self.diagnostic=dict(category=category,detail=detail,retryable=retryable,**diagnostic)
        super().__init__(json.dumps(self.diagnostic,ensure_ascii=True))

def parse_response(raw, endpoint="chat"):
    meta=dict(bytes=len(raw),sha256=hashlib.sha256(raw).hexdigest())
    if not raw.strip(): raise OllamaError("empty_response","Empty HTTP body",True,**meta)
    try:
        text=raw.decode("utf-8-sig")
        try: packets=[json.loads(text)]
        except json.JSONDecodeError: packets=[json.loads(x) for x in text.splitlines() if x.strip()]
    except (UnicodeError,ValueError) as exc:
        raise OllamaError("invalid_envelope",type(exc).__name__,True,**meta) from exc
    if not packets or any(not isinstance(p,dict) for p in packets):
        raise OllamaError("invalid_envelope","Expected object packets",False,**meta)
    parts=[]
    for p in packets:
        if p.get("error"):
            raise OllamaError("server_error",str(p["error"])[:400],False,**meta)
        msg=p.get("message",{})
        part=msg.get("content","") if endpoint=="chat" and isinstance(msg,dict) else p.get("response","")
        if not isinstance(part,str):raise OllamaError("invalid_content","Expected text content",False,**meta)
        parts.append(part)
    last=packets[-1]
    diag=dict(meta,packets=len(packets),done_reason=last.get("done_reason"),output_tokens=last.get("eval_count"),prompt_tokens=last.get("prompt_eval_count"))
    if last.get("done") is not True:raise OllamaError("incomplete_stream","Missing final done marker",True,**diag)
    if last.get("done_reason")=="length":raise OllamaError("token_limit","Output truncated",True,**diag)
    content="".join(parts).strip()
    if not content:raise OllamaError("empty_content","No final answer; thinking is not an answer",True,**diag)
    if content.startswith("```") and content.endswith("```"):
        content=content.split("\n",1)[-1][:-3].strip()
    try: value=json.loads(content)
    except ValueError as exc:raise OllamaError("invalid_json","Final answer is not JSON",True,**diag) from exc
    if not isinstance(value,dict):raise OllamaError("invalid_json","Expected JSON object",False,**diag)
    return value,diag

class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self,*args,**kwargs):return None

def http(path,payload=None,timeout=120):
    if path not in ("/api/chat","/api/generate","/api/tags","/api/version"):raise ValueError("Unknown local endpoint")
    req=urllib.request.Request("http://127.0.0.1:11434"+path,
        data=None if payload is None else json.dumps(payload).encode("utf-8"),
        headers={"Content-Type":"application/json"})
    try:
        with urllib.request.build_opener(urllib.request.ProxyHandler({}),NoRedirect()).open(req,timeout=timeout) as r:
            raw=r.read(8*1024*1024+1)
        if len(raw)>8*1024*1024:raise OllamaError("body_limit","Response exceeds 8 MiB")
        return raw
    except urllib.error.HTTPError as exc:
        # Do not dump image data, prompts or arbitrary response bodies to logs.
        raise OllamaError("http_error",str(exc.reason)[:150],exc.code in (429,502,503,504),http_status=exc.code) from exc
    except (urllib.error.URLError,TimeoutError,OSError) as exc:
        raise OllamaError("connection_error",str(exc)[:200],True) from exc

def model_digest(model):
    try: tags=json.loads(http("/api/tags",timeout=10))
    except (ValueError,TypeError) as exc:raise OllamaError("invalid_tags","Invalid model registry") from exc
    if not isinstance(tags,dict) or not isinstance(tags.get("models"),list):raise OllamaError("invalid_tags","Invalid model registry")
    for item in tags["models"]:
        if not isinstance(item,dict):continue
        if item.get("name")==model or item.get("model")==model:
            if item.get("digest"):return item["digest"]
    raise OllamaError("missing_model","Model not installed or digest unavailable",model=model)

def structured(payload,endpoint="chat",validator=None,timeout=180,budgets=(1536,3072),on_attempt=None):
    if endpoint not in ("chat","generate"):raise ValueError("Unsupported endpoint")
    for i,budget in enumerate(budgets,1):
        request=dict(payload,stream=False,options=dict(payload.get("options",{}),num_predict=budget))
        started=time.monotonic()
        try:
            if on_attempt:on_attempt()  # counts every real request, including retries
            value,diag=parse_response(http("/api/"+endpoint,request,timeout),endpoint)
            if validator:
                try:validator(value)
                except ValueError as exc:raise OllamaError("schema_error",str(exc)[:200],True,**diag) from exc
            diag.update(attempt=i,token_budget=budget,seconds=round(time.monotonic()-started,3))
            print(json.dumps(dict(event="ollama_success",**diag)),flush=True)
            return value,diag
        except OllamaError as exc:
            print(json.dumps(dict(event="ollama_failure",attempt=i,token_budget=budget,**exc.diagnostic)),flush=True)
            if not exc.retryable or i==len(budgets):raise
            time.sleep(.5)
