"""Attach a validated X-Request-ID to request state and response headers."""
import re
import uuid
_ID = re.compile(rb"[A-Za-z0-9_.-]{1,64}")
_HEADER = b"x-request-id"

class RequestIdMiddleware:
    def __init__(self, app, *, trust_incoming: bool = False):
        self.app=app
        self.trust_incoming=trust_incoming

    async def __call__(self, scope, receive, send):
        if scope["type"]!="http":
            await self.app(scope,receive,send)
            return
        incoming=[value for name,value in scope.get("headers",[]) if name.lower()==_HEADER]
        request_id=(incoming[0] if self.trust_incoming and len(incoming)==1 and _ID.fullmatch(incoming[0])
                    else uuid.uuid4().hex.encode("ascii"))
        child=dict(scope)
        child["state"]={**scope.get("state",{}),"request_id":request_id.decode("ascii")}
        async def send_with_id(message):
            if message["type"]=="http.response.start":
                headers=[(name,value) for name,value in message.get("headers",[])
                         if name.lower()!=_HEADER]
                message={**message,"headers":[*headers,(_HEADER,request_id)]}
            await send(message)
        await self.app(child,receive,send_with_id)
