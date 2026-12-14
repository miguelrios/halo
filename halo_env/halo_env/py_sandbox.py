"""The child process of the ``python`` baseline: runs one model-written ``run(inputs, call, judge)`` function.

Started by :mod:`halo_env.python_mode` as ``python -I -S py_sandbox.py`` (under ``unshare -rn``, no network, when the
kernel allows it). Line-delimited JSON over stdin and stdout; the parent holds the world and the judge:

    parent -> child   {"code": "...", "inputs": {...}}
    child  -> parent  {"op": "call", "tool": "...", "args": {...}}  |  {"op": "judge", "question", "text", "answers"}
    parent -> child   {"ok": true, "result": ...}  |  {"ok": false, "code": "...", "message": "..."}
    child  -> parent  {"op": "done", "output": ...}  |  {"op": "error", "kind": "...", "message": "..."}

Inside, the program gets a reduced set of builtins (no ``open``, ``exec``, ``eval``, ``compile``, ``input``) and may
import only a few pure modules (``ALLOWED_IMPORTS``); CPU time, memory, file writes and child processes are capped by
rlimits. This bounds an ordinary program's mistakes; it is not a boundary against a program written to escape it
(the network namespace is the OS-level part).
"""

import builtins
import json
import sys

ALLOWED_IMPORTS = frozenset(
    {"json", "math", "re", "datetime", "collections", "itertools", "functools", "statistics", "decimal", "fractions", "string", "operator", "copy", "typing", "dataclasses", "enum",
     # datetime imports these itself, through the program's __import__: strptime needs _strptime, strftime needs time.
     # Both are pure stdlib; time adds nothing datetime.now() does not already give.
     "_strptime", "time"}
)
REMOVED_BUILTINS = ("open", "exec", "eval", "compile", "input", "breakpoint", "help", "exit", "quit", "__loader__", "__spec__")


class ToolError(Exception):
    """A tool refused the call; the world is unchanged. ``code`` is e.g. not_found, invalid_arguments, invalid_state."""

    def __init__(self, code, message):
        super().__init__(f"{code}: {message}")
        self.code = code
        self.message = message


def _limits(cpu_s, memory_mb):
    try:
        import resource

        resource.setrlimit(resource.RLIMIT_CPU, (cpu_s, cpu_s + 1))
        resource.setrlimit(resource.RLIMIT_AS, (memory_mb * 2**20, memory_mb * 2**20))
        resource.setrlimit(resource.RLIMIT_FSIZE, (0, 0))
        resource.setrlimit(resource.RLIMIT_NPROC, (0, 0))
    except (ImportError, ValueError, OSError):
        pass


def main():
    stdin, stdout = sys.stdin, sys.stdout
    sys.stdout = sys.stderr  # print() in the program goes to stderr, never into the protocol

    def send(obj):
        stdout.write(json.dumps(obj, default=str) + "\n")
        stdout.flush()

    def receive():
        line = stdin.readline()
        if not line:
            raise SystemExit(0)
        return json.loads(line)

    job = receive()
    _limits(int(job.get("cpu_s", 30)), int(job.get("memory_mb", 1024)))

    def call(tool, args=None):
        send({"op": "call", "tool": tool, "args": args or {}})
        reply = receive()
        if not reply.get("ok"):
            raise ToolError(reply.get("code", "error"), reply.get("message", ""))
        return reply["result"]

    def judge(question, text, answers):
        send({"op": "judge", "question": question, "text": text, "answers": list(answers)})
        reply = receive()
        if not reply.get("ok"):
            raise ToolError(reply.get("code", "judge_failed"), reply.get("message", ""))
        return reply["result"]

    real_import = builtins.__import__

    def guarded_import(name, globals=None, locals=None, fromlist=(), level=0):
        if level != 0 or name.split(".")[0] not in ALLOWED_IMPORTS:
            raise ImportError(f"import of {name!r} is not allowed here")
        return real_import(name, globals, locals, fromlist, level)

    safe = {k: v for k, v in vars(builtins).items() if k not in REMOVED_BUILTINS}
    safe["__import__"] = guarded_import
    namespace = {"__builtins__": safe, "__name__": "program", "ToolError": ToolError}
    try:
        code = builtins.compile(job["code"], "<program>", "exec")
        builtins.exec(code, namespace)
        fn = namespace.get("run")
        if not callable(fn):
            send({"op": "error", "kind": "no_run", "message": "the program defines no function run(inputs, call, judge)"})
            return
        output = fn(job["inputs"], call, judge)
        send({"op": "done", "output": output})
    except SystemExit:
        raise
    except BaseException as exc:  # the program's failure, reported to the parent
        send({"op": "error", "kind": type(exc).__name__, "message": str(exc)[:500]})


if __name__ == "__main__":
    main()
