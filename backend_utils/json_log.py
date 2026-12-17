"""Logging formatter for machine-readable service logs. Do not log secret messages."""
import datetime
import json
import logging

class JsonFormatter(logging.Formatter):
    def __init__(self, fields: tuple[str,...] = ("request_id","component")):
        super().__init__()
        if set(fields) & {"timestamp","level","logger","message","exception_type"}:
            raise ValueError("context fields must not override standard fields")
        self.fields=fields

    def format(self, record: logging.LogRecord) -> str:
        result={
            "timestamp":datetime.datetime.fromtimestamp(record.created,datetime.timezone.utc).isoformat(),
            "level":record.levelname, "logger":record.name, "message":record.getMessage(),
        }
        for field in self.fields:
            if hasattr(record,field):
                value=getattr(record,field)
                if isinstance(value,(str,int,bool)) or value is None:
                    result[field]=value
        if record.exc_info and record.exc_info[0]:
            result["exception_type"]=record.exc_info[0].__name__
        return json.dumps(result,ensure_ascii=True,separators=(",",":"),allow_nan=False)
