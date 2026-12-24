"""agent 寫的任何 Python 程式，開檔、刪改檔、連網、叫用其他程式之前都先經過這裡（Python 的 audit hook）。
由虛擬環境的 tmh_sandbox.pth 自動載入，只有設了 TMH_ROOT 才生效。
規則是「沒有列出的地方都不能碰」：只開放工作目錄、Python 與套件、系統資料夾、暫存與字型快取。
限制：只管 Python 自己發出的動作。原生函式庫直接開檔、被叫起來的外部程式自己做的事，這裡看不到。"""
import json
import os
import sys
import time

ROOT = os.environ.get("TMH_ROOT", "")
PROTECTED = ("data", "harness", ".hooks", ".claude", ".harness_log", "models", "artifacts",
             "prompt.md", "claude.md", "agents.md", "predict.py", "experiments.csv", "selection.json")
WRITERS = ("harness/run_experiment.py", "harness/stop_gate.py", ".hooks/guard.py")


def norm(p):
    p = os.path.abspath(p).replace("\\", "/").lower()
    return p[4:] if p.startswith("//?/") else p


def inside(p, d):
    return p == d or p.startswith(d.rstrip("/") + "/")


def trusted(root):
    """只有檢查程式自己可以寫受保護的檔案；執行實驗檔的子程序（--worker）不行。"""
    args, i = sys.orig_argv[1:], 0
    while i < len(args) and args[i].startswith("-"):
        if args[i] in ("-c", "-m"):
            return False
        i += 2 if args[i] in ("-X", "-W") else 1
    return i < len(args) and norm(args[i]) in [f"{root}/{w}" for w in WRITERS] and "--worker" not in args


def install():
    root, home = norm(ROOT), norm(os.path.expanduser("~"))
    first = [root, norm(sys.prefix), norm(sys.base_prefix)]
    closed = [norm(p) for p in os.environ.get("TMH_CLOSED", "").split(os.pathsep) if p]
    system = [os.environ.get("SystemRoot", "C:/Windows")] if os.name == "nt" else ["/usr", "/lib", "/lib64", "/bin", "/sbin", "/etc", "/proc", "/sys", "/dev", "/opt", "/System", "/Library"]
    temp = os.environ.get("TEMP") or os.environ.get("TMPDIR") or "/tmp"
    ok = [norm(p) for p in [temp, os.path.realpath(temp), *system]]
    ok += [f"{home}/{d}" for d in ("appdata/roaming/python", "appdata/local/matplotlib", "appdata/local/microsoft/windows/fonts",
                                   ".matplotlib", ".cache/matplotlib", ".config/matplotlib", ".cache/fontconfig", ".local/lib", ".fonts")]
    writer, log, busy = trusted(root), os.path.join(ROOT, ".harness_log", "sandbox.jsonl"), [False]

    def allowed(p):
        if any(inside(p, d) for d in first):
            return True
        return not any(inside(p, c) for c in closed) and (p.startswith("//./") or any(inside(p, d) for d in ok))

    def deny(what, detail, why):
        if not busy[0]:
            busy[0] = True
            try:
                os.makedirs(os.path.dirname(log), exist_ok=True)
                with open(log, "a", encoding="utf-8") as f:
                    f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "event": what, "target": str(detail)[-200:]}, ensure_ascii=False) + "\n")
            finally:
                busy[0] = False
        raise PermissionError(f"[sandbox] 已擋下 {what}：{detail}，{why}")

    def reach(event, path, write=False):
        p = norm(os.fsdecode(path))
        if not allowed(p) and (write or os.path.lexists(p)):  # 套件會試探不存在的系統檔，讓它自己找不到就好
            deny(event, p, "不在工作目錄內")
        return p

    def change(event, path):
        p = reach(event, path, write=True)
        if not writer and inside(p, root) and p[len(root) + 1:].split("/")[0] in PROTECTED and "/__pycache__" not in p:
            deny(event, p, "受保護，只能讀不能改")

    def call(event, cmd, cwd):
        """叫用其他程式：工作位置要在允許的地方，指令裡不能提到關起來的地方，也不能往上層走。"""
        base = reach(event, cwd or os.getcwd())
        parts = cmd.split() if isinstance(cmd, str) else [os.fsdecode(c) for c in cmd or []]
        text = " ".join(parts).replace("\\", "/").lower()
        for c in [*closed, home]:
            at = text.find(c)
            while at >= 0:
                end = min((i for i in (text.find(q, at + len(c)) for q in "\"' ;|&>") if i >= 0), default=len(text))
                if not allowed(text[at:end]):
                    deny(event, text[at:end], "不在工作目錄內")
                at = text.find(c, end)
        for w in parts:
            w = w.strip("\"'").replace("\\", "/")
            if ".." in w.split("/") and not allowed(norm(os.path.join(base, w))):
                deny(event, w, "不在工作目錄內")

    def hook(event, args):
        if busy[0]:
            return
        if event == "open" and isinstance(args[0], (str, bytes, os.PathLike)):
            mode, flags = args[1], args[2] if len(args) > 2 and isinstance(args[2], int) else 0
            write = any(c in mode for c in "wax+") if isinstance(mode, str) else bool(flags & (os.O_WRONLY | os.O_RDWR))
            (change if write else reach)(event, args[0])
        elif event in ("os.listdir", "os.scandir", "os.chdir") and isinstance(args[0], (str, bytes, os.PathLike)):
            reach(event, args[0])
        elif event in ("os.remove", "os.rmdir", "os.truncate", "os.rename", "os.link", "os.symlink"):
            for p in args[:2 if event in ("os.rename", "os.link", "os.symlink") else 1]:
                if isinstance(p, (str, bytes, os.PathLike)):
                    change(event, p)
        elif event == "socket.connect":
            host = args[1][0] if isinstance(args[1], tuple) else ""
            if host not in ("127.0.0.1", "::1", "localhost", ""):
                deny("連網", host, "這個環境不開放網路")
        elif event == "subprocess.Popen":
            call(event, args[1], args[2])
        elif event == "os.system":
            call(event, args[0], None)

    sys.addaudithook(hook)


if ROOT:
    install()
