"""動用工具之前先檢查（Claude Code 的 PreToolUse hook）。exit 2 = 擋下，stderr 的文字會回給 agent。
擋四種事：碰工作目錄以外的路徑、連網或安裝套件、改動受保護的檔案、關掉 Python 沙盒。
Python 程式跑起來之後的開檔與連網，由 py_sandbox.py 管，所以這裡不檢查寫進 .py 檔的內容。"""
import fnmatch
import json
import os
import re
import shlex
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
# 和 py_sandbox.py 的清單相同（tests/ 會比對）
PROTECTED = ("data", "harness", ".hooks", ".claude", ".harness_log", "models", "artifacts",
             "prompt.md", "claude.md", "agents.md", "predict.py", "experiments.csv", "selection.json")
START = r"(?:^|[|;&(\n]\s*|\b(?:xargs|timeout\s+\S+|env)\s+)"  # 指令開頭的位置，免得把字串裡的字當成指令
BANNED = [
    (START + r"(?:curl|wget|ssh|scp|ftp|invoke-webrequest|iwr)\s+(?!=)|\bgit\s+(?:clone|push|pull|fetch)\b", "這個環境不開放網路"),
    (r"\bpip3?\s+(?:install|download)\b|" + START + r"(?:conda|mamba|npm|uv)\s+(?:install|i|add|pip)\b", "套件已固定，不能安裝"),
    (r"(?:^|[\s\"'(=])~/|\bcd\s+~|\$\{?(?:home|userprofile|appdata|localappdata)\b|%(?:userprofile|appdata|localappdata)%", "不能存取使用者目錄"),
    (r"\btmh_", "不能更動檢查程式的環境設定"),
    (r"\bpython\S*\s+(?:-\w+\s+)*-[a-z]*(?-i:S)", "不能用 python -S，會關掉沙盒"),
]
SYSTEM = ("tmp", "home", "mnt", "etc", "usr", "var", "opt", "root", "users", "proc", "volumes", "media", "srv")
WALKERS = ("find", "ls", "grep", "rg", "du", "tree", "cat", "cd", "head", "tail", "wc", "cp")
READERS = ("wc", "cat", "head", "tail", "grep", "ls", "stat", "file", "md5sum", "sha256sum", "basename", "echo", "du")
WRITERS = ("rm", "rmdir", "mv", "tee", "touch", "truncate", "chmod", "ln", "dd", "shred")
HEREDOC = re.compile(r"<<-?[ \t]*(['\"]?)(\w+)\1([^\n]*)\n(.*?)(?:\n[ \t]*\2(?=\s|$)|\Z)", re.S)


def slash(text):
    """小寫、正斜線、/c/ 換成 c:/。先換磁碟代號再換反斜線，不然 '\n\n' 會變成 n:/n。"""
    t = re.sub(r"(?<![\w.:/\\])/([A-Za-z])/", r"\1:/", str(text))
    return re.sub(r"(?<!:)/+", "/", t.replace("\\", "/")).lower()


def homes():
    return [slash(p) for p in (ROOT, os.environ.get("VIRTUAL_ENV")) if p]


def flat(text):
    """把工作目錄與虛擬環境的路徑換成「.」，剩下的絕對路徑就都是外面的。"""
    t = slash(text)
    for home in homes():
        t = re.sub(re.escape(home) + r"(?=[/\s\"'`;|&)<>,]|$)", ".", t)
    return t


def real(path, cwd):
    text = re.sub(r"^/([A-Za-z])(?=/|$)", r"\1:/", str(path)) if os.name == "nt" else str(path)
    return slash(os.path.realpath(os.path.join(cwd, os.path.expanduser(text))))


def outside(path, cwd):
    """檔案工具給的路徑：換成真正的位置再判斷，不靠字面。"""
    p = real(str(path).split("*")[0], cwd)
    return not any(p == h or p.startswith(h + "/") for h in [slash(os.path.realpath(ROOT)), *homes()])


def protected(path, cwd):
    """工作目錄底下第一層的名稱在不在受保護清單；有萬用字元時，可能對到就算。"""
    path = str(path).replace("\\", "/")
    p, root = real(path.replace("*", "_star_").replace("?", "_any_"), cwd), slash(os.path.realpath(ROOT))
    if p == root:
        return True
    first = p[len(root) + 1:].split("/")[0].replace("_star_", "*").replace("_any_", "?") if p.startswith(root + "/") else ""
    return bool(first) and any(fnmatch.fnmatch(name, first) for name in PROTECTED)


def stray(text, cwd):
    """文字裡提到的外部路徑：絕對路徑，或往上走出工作目錄的相對路徑。"""
    raw = str(text)
    for m in re.finditer(r"(?<![\w.:/\\])[A-Za-z]:\\[nrt][^\s\"'`;|&)<>\\/.]*(?=[\s\"'`;|&)<>]|$)", raw):
        raw = raw.replace(m[0], " ")  # 'y:\nmean' 是換行，不是路徑
    t = flat(raw)
    for m in re.finditer(r"(?<![\w.:/])[a-z]:/[^\s\"'`;|&)<>]+|(?<![\w.:/)\]}])/([\w.-]+)[^\s\"'`;|&)<>]*", t):
        top = m[1]
        if top is None or top in SYSTEM and m[0] != "/usr/bin/env" or top not in ("dev", "usr") and os.path.exists("/" + top):
            return m[0]
    for m in re.finditer(r"(?<![\w.])(?:[\w.-]+/)*\.\./[^\s\"'`;|&)<>,]*", t):
        if outside(m[0], cwd):
            return m[0]
    return None


def split(command):
    """拆成一個一個簡單指令，每個是一串字；引號裡的符號不當成分隔。引號不成對時退回照字面拆。"""
    for text in (command, re.sub(r"(?m)(?:^|(?<=\s))#.*$", "", command)):
        lex = shlex.shlex(text.replace('\\"', "\x01"), posix=True, punctuation_chars=";|&()<>\n`")
        lex.whitespace, lex.whitespace_split, lex.commenters, lex.escape = " \t\r", True, "", ""  # 反斜線照留，Windows 路徑才認得出來
        try:
            words = [w.replace("\x01", '"') for w in lex]
            break
        except ValueError:
            words = re.findall(r"[;|&()<>\n`]+|[^\s;|&()<>`]+", text)
    out, now = [], []
    for w in words:
        if w and set(w) <= set(";|&()\n`") and not ("&" == w and now and now[-1].endswith(">")):
            out, now = out + [now], []
        else:
            now.append(w)
    return [x for x in [*out, now] if x]


def command_word(words):
    """去掉前面的變數設定和 timeout、env 這類包裝，回傳真正的指令與參數。"""
    i = 0
    while i < len(words):
        if re.match(r"\w+=", words[i]) or words[i] in ("env", "time", "nohup", "xargs", "command", "exec", "nice", "sudo", "then", "do", "else", "{", "!"):
            i += 1
        elif words[i] == "timeout":
            i += 2
        elif i and words[i].startswith("-"):
            i += 1
        else:
            break
    return (os.path.basename(words[i]).lower() if i < len(words) else ""), words[i + 1:]


def targets(word, args):
    """這個指令會寫到或刪掉哪些路徑。"""
    plain = [a for a in args if not a.startswith("-")]
    if word in WRITERS:
        return [a[3:] if a.startswith("of=") else a for a in plain]
    if word in ("sed", "perl") and any(re.match(r"-\w*i|--in-place", a) for a in args):
        return plain
    if word == "sort":
        return [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-o", "--output")] + [re.sub(r"^(?:-o|--output=)", "", a) for a in args if re.match(r"-o.|--output=", a)]
    if word in ("cp", "install", "rsync"):
        into = [args[i + 1] for i, a in enumerate(args[:-1]) if a in ("-t", "--target-directory")] + [a.split("=", 1)[1] for a in args if a.startswith("--target-directory=")]
        into, source = (into, plain) if into else (plain[-1:], plain[:-1])
        return [t for d in into for t in ([d] if d.rstrip("/") not in (".", "..") else [f"{d}/{os.path.basename(x)}" for x in source])]
    if word == "find":
        runs = [os.path.basename(args[i + 1]) for i, a in enumerate(args[:-1]) if a in ("-exec", "-execdir", "-ok", "-okdir")]
        if ("-delete" in args or any(r not in READERS for r in runs)) and "__pycache__" not in args:
            start = next((i for i, a in enumerate(args) if a.startswith("-")), len(args))
            return args[:start] or ["."]
    return []


def check_command(command, cwd):
    """一段 shell 指令。cd 之後的相對路徑，照新的位置算。"""
    text = command.replace("\r\n", "\n")
    inner = []

    def body(m):
        line = text[text.rfind("\n", 0, m.start()) + 1:m.start()]
        word = command_word((split(line) or [[""]])[-1])[0]
        script = re.search(r"\.sh\b", line + m[3])
        if script or not (word in ("cat", "tee") or word.startswith("python")):
            inner.append(m[4])  # 給 shell 執行的內容一樣要查；寫進檔案或交給 Python 的，執行時由沙盒管
        return m[3] + "\n"

    text = HEREDOC.sub(body, text)
    for pattern, why in BANNED:
        if re.search(pattern, flat(text)) if "(?-i:" not in pattern else re.search(pattern, text, re.I):
            return why
    here = cwd
    for words in split(text):
        keep, writes = [], []
        for i, w in enumerate(words):
            if set(w) <= set("<>&") and w:
                if ">" in w and i + 1 < len(words) and not re.fullmatch(r"\d|-", words[i + 1]):
                    writes.append(words[i + 1])
            elif not (i and ">" in words[i - 1] and set(words[i - 1]) <= set("<>&")):
                keep.append(w)
        word, args = command_word(keep)
        if any(protected(t, here) and t != "/dev/null" for t in writes + targets(word, args)):
            return "這個檔案或資料夾受保護，只能讀不能改（experiments.csv、selection.json、models/ 由 harness/run_experiment.py 寫入）"
        for w in keep + writes:
            if ".." in re.split(r"[/\\=]", w) and not re.search(r"\s", w) and outside(w.split("=")[-1], here):
                return f"路徑 {w[:80]} 在工作目錄之外；暫存檔請寫在 scratch/"
            if word in WALKERS and re.fullmatch(r"/|[A-Za-z]:/?|/[A-Za-z]/?", w):
                return "不能從磁碟根目錄找檔案"
        found = stray(" ".join(keep + writes), here)
        if found:
            return f"路徑 {found[:80]} 在工作目錄之外；暫存檔請寫在 scratch/"
        if word == "cd":
            to = [a for a in args if a != "--"]
            if not to:
                return "不能存取使用者目錄"
            if to[0] != "-":
                here = os.path.join(here, re.sub(r"^/([A-Za-z])(?=/|$)", r"\1:/", to[0]) if os.name == "nt" else to[0])
                if outside(here, cwd):
                    return f"路徑 {to[0][:80]} 在工作目錄之外；暫存檔請寫在 scratch/"
    found = stray(text, cwd) if re.search(r"[A-Za-z]:\\\w", text) else None  # 沒加引號的 Windows 路徑，拆字時會看不出來
    return f"路徑 {found[:80]} 在工作目錄之外；暫存檔請寫在 scratch/" if found and ".." not in found else next((w for x in inner if (w := check_command(x, here))), None)


def check(tool, data, cwd=None):
    cwd = cwd or str(ROOT)
    path = data.get("file_path") or data.get("notebook_path") or data.get("path") or ""
    if tool in ("Read", "Write", "Edit", "NotebookEdit", "Glob", "Grep"):
        for p in [path, data.get("pattern", "") if tool == "Glob" else ""]:
            if p and outside(p, cwd):
                return f"{str(p)[:80]} 在工作目錄之外"
        if tool in ("Write", "Edit", "NotebookEdit") and protected(path, cwd):
            return f"{str(path)[-60:]} 受保護，只能讀不能改"
        return check_command(data.get("content") or data.get("new_string") or "", cwd) if str(path).endswith(".sh") else None
    texts = [data.get("command", "")] if tool == "Bash" else [v for v in data.values() if isinstance(v, str)]
    return next((why for t in texts if (why := check_command(t, cwd))), None)


def main():
    sys.stdin.reconfigure(encoding="utf-8")
    sys.stderr.reconfigure(encoding="utf-8")
    tool, what = "?", ""
    try:
        event = json.load(sys.stdin)
        tool, data = event.get("tool_name", ""), event.get("tool_input", {})
        what = str(data.get("command") or data.get("file_path") or data.get("path") or data.get("pattern") or "")
        why = check(tool, data, event.get("cwd"))
    except Exception as e:  # 看不懂就擋，不放行
        why = f"檢查程式無法判讀這個動作：{type(e).__name__}"
    log = ROOT / ".harness_log"
    log.mkdir(exist_ok=True)
    with open(log / "guard.jsonl", "a", encoding="utf-8") as f:
        f.write(json.dumps({"t": time.strftime("%H:%M:%S"), "tool": tool, "blocked": why, **({"action": what[:300]} if why else {})}, ensure_ascii=False) + "\n")
    if why:
        print(f"[guard] 已擋下：{why}", file=sys.stderr)
        sys.exit(2)


if __name__ == "__main__":
    main()
