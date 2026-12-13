"""Record route identity and writer lengths. Request and reply bytes pass through unchanged."""
from collections import Counter
from contextlib import contextmanager
import hashlib
import io
import json
import threading
import urllib.request
from halo_env import js_surface
import ink_service as svc


def phase(messages):
    if all(m.get('role')!='assistant' for m in messages):
        return 'initial'
    return 'recovery' if messages[-1].get('content') in (js_surface.LENGTH_NUDGE, js_surface.EMPTY_NUDGE) else 'repair'


def observation(data):
    choice=data['choices'][0]
    msg=choice['message']
    field=next((f for f in ('reasoning','reasoning_content') if isinstance(msg.get(f),str)),None)
    usage=data.get('usage') or {}
    details=usage.get('completion_tokens_details') or {}
    n=details.get('reasoning_tokens')
    reason=None if n is not None else ('usage absent' if not usage else
        'completion details absent' if not details else 'reasoning_tokens absent or null')
    return dict(reasoning_tokens=n,reasoning_field=field,reasoning_chars=len(msg[field]) if field else None,
                missing_reason=reason,completion_tokens=usage.get('completion_tokens'),
                native_calls=len(msg.get('tool_calls') or []),empty=not (msg.get('content') or '').strip(),
                finish=choice.get('finish_reason'))


@contextmanager
def audit(args,ids):
    route=args.model
    original=urllib.request.urlopen
    destinations={args.base_url+"/chat/completions":"chat",args.base_url+"/completions":"label",
                  args.base_url.removesuffix("/v1")+"/tokenize":"tokenize"}
    lock=threading.Lock()
    writers=[]
    errors=[]
    counts=Counter()
    def checked(req,*a,**kw):
        if not isinstance(req,urllib.request.Request) or req.full_url not in destinations:
            return original(req,*a,**kw)
        body=json.loads(req.data)
        kind=destinations[req.full_url]
        if kind=='chat' and 'seed' in body:
            kind='writer'
        with lock:
            counts[kind]+=1
        def require(holds,check):
            if not holds:
                with lock:errors.append(f"{kind} {check}")
                raise ValueError(f"{kind} {check}")
        require(body["model"]==route,"request identity mismatch")
        if kind=='label':
            require(body.get("max_tokens")==1 and body.get('logprobs')==20 and body['temperature']==0,"label settings")
            require(body["prompt"][-2:]==[ids[k] for k in ('<|message_model|>','<|content_text|>')],"label prefill")
        elif 'messages' in body:
            require(body.get('chat_template_kwargs')==svc.OFF,'thinking effort')
        rec=None
        if kind=='writer':
            require(body['max_tokens']==args.max_tokens and body['temperature']==0.6 and body['top_p']==0.95,'sampling')
            require(kw.get('timeout')==args.request_timeout,'timeout')
            rec=dict(phase=phase(body["messages"]),seed=body['seed'],request=hashlib.sha256(req.data).hexdigest())
            with lock:
                rec["index"]=len(writers)
                writers.append(rec)
        try:
            with original(req,*a,**kw) as response:
                raw=response.read()
            if kind!='tokenize':
                result=json.loads(raw)
                require(result.get('model')==route,'response identity mismatch')
                if rec is not None:
                    rec.update(observation(result))
            return io.BytesIO(raw)
        except Exception as exc:
            if rec is not None:
                rec.update(error=type(exc).__name__,reasoning_tokens=None,reasoning_chars=None,missing_reason='request or response error')
            raise
    urllib.request.urlopen=checked
    try:
        yield dict(writers=writers,counts=counts,identity_errors=errors)
    finally:
        urllib.request.urlopen=original
