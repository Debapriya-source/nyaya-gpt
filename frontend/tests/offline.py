"""Observe Python socket requests during one synthetic Ollama classification."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]))
attempts=set()
def monitor(event,args):
    if event in ("socket.connect","socket.getaddrinfo"):
        endpoint=args[1] if event=="socket.connect" else args[:2]
        if isinstance(endpoint,tuple) and len(endpoint)>1 and endpoint[0] in ("127.0.0.1","::1") and endpoint[1]!=11434:
            return  # Windows asyncio opens an ephemeral localhost self-pipe.
        attempts.add(endpoint[:2])
        if endpoint[:2]!=("127.0.0.1",11434):
            raise PermissionError("External socket blocked")
sys.addaudithook(monitor)
from api.infer import route,LOCAL
try:
    print("Classification:",route("Explain Article 21",LOCAL))
finally:
    print("Observed Python socket destinations:",attempts)
    assert attempts=={("127.0.0.1",11434)}


