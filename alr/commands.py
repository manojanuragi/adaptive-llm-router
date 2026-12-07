"""Recognise everyday requests that a Tier-0 tool can answer exactly.

Every rule must match the *whole* request, so "what is 15% of 240" is a
calculation while "what is 15% of revenue growth worth?" goes to a model.
A wrong match gives a confidently wrong answer; a miss only costs a cheap
model call. When in doubt, don't match.
"""
from __future__ import annotations

import re
from typing import Any, Callable, Dict, List, Optional, Tuple

from .quick_tools import QUICK_TOOLS, ToolInputError

Args = Dict[str, Any]

POLITE = re.compile(r"^(?:(?:please|hey|hi|ok|can you|could you|would you)[\s,]+)+", re.I)
WHAT_IS = r"(?:what(?:'s|\s+is|\s+are)\s+)"
SHOW = r"(?:(?:show|list|print|get|give)\s+(?:me\s+)?)"
# Bare "9/11", "24/7" or "555-1234" is more likely a name than a sum.
NOT_A_SUM = re.compile(r"\d+([-/]\d+){1,2}")
PATH = r"[\"'`]?(?P<path>[\w./~-]+)[\"'`]?"
FILE = r"[\"'`]?(?P<path>[\w./-]*\.\w{1,10}|[\w./-]*(?:Dockerfile|Makefile|LICENSE))[\"'`]?"

_ACTIONS = {
    r"(?:uppercase|upper\s*case|to\s+uppercase|convert\s+to\s+uppercase)": "uppercase",
    r"(?:lowercase|lower\s*case|to\s+lowercase|convert\s+to\s+lowercase)": "lowercase",
    r"(?:title\s*case|convert\s+to\s+title\s*case)": "title case",
    r"sort\s+(?:these\s+|the\s+)?lines(?:\s+alphabetically)?": "sort lines",
    r"(?:remove\s+duplicate|deduplicate|dedupe|unique)\s+(?:these\s+|the\s+)?lines": "unique lines",
    r"(?:base64\s+encode|encode\s+(?:to|in|as)\s+base64)": "base64 encode",
    r"(?:base64\s+decode|decode\s+(?:this\s+)?base64)": "base64 decode",
    r"url\s*-?encode": "url encode",
    r"url\s*-?decode": "url decode",
    r"(?:md5)(?:\s+(?:hash|checksum))?(?:\s+of)?": "md5",
    r"(?:sha-?1)(?:\s+(?:hash|checksum))?(?:\s+of)?": "sha1",
    r"(?:sha-?256)(?:\s+(?:hash|checksum))?(?:\s+of)?": "sha256",
}


def _offset(m) -> Args:
    days = int(m["n"]) * (7 if m["unit"].lower().startswith("week") else 1)
    return {"offset_days": -days if m["dir"].lower() in ("ago", "before today") else days}


def _groups(m) -> Args:
    return {k: v for k, v in m.groupdict().items() if v}


def _fixed(**args) -> Callable:
    return lambda m: args


# (tool, whole-request regex, arguments from the match)
_RULES: List[Tuple[str, str, Callable]] = [
    # time and dates
    ("current_time", r"(?:(?:" + WHAT_IS + r"|what\s+)?(?:the\s+)?(?:current\s+|local\s+)?time(?:\s+(?:is\s+it|now|right\s+now))*)"
                     r"(?:\s+in\s+(?P<place>[a-z_ ]{2,40}?))?(?:\s+(?:right\s+)?now)?", _groups),
    ("current_time", WHAT_IS + r"?(?:today'?s\s+date|the\s+date(?:\s+today)?|the\s+current\s+date|current\s+date|today)"
                     r"|what\s+(?:day|date)\s+is\s+(?:it|today)(?:\s+today)?", _fixed()),
    ("date_math", r"(?:how\s+many\s+)?days\s+(?:until|till|to)\s+(?P<end>.{3,30})", _groups),
    ("date_math", r"(?:how\s+many\s+)?days\s+(?:are\s+(?:there\s+)?)?(?:between|from)\s+(?P<start>.{3,30}?)\s+(?:and|to)\s+(?P<end>.{3,30})", _groups),
    ("date_math", r"what\s+(?:day|date)\s+(?:is|was|will\s+it\s+be)\s+(?P<n>\d{1,5})\s+(?P<unit>days?|weeks?)\s+(?P<dir>from\s+(?:now|today)|ago)", _offset),
    ("date_math", r"what\s+day\s+(?:of\s+the\s+week\s+)?(?:is|was)\s+(?P<weekday_of>.{5,30})", _groups),
    ("timestamp_convert", r"(?:convert\s+)?(?:unix\s+|epoch\s+)?timestamp\s+(?P<timestamp>\d{9,13})(?:\s+to\s+(?:a\s+)?(?:date|time|datetime))?", _groups),
    # numbers
    ("unit_convert", r"(?:convert\s+|" + WHAT_IS + r")?(?P<value>-?[\d,]*\.?\d+)\s*(?P<from>°?[a-z/]+)\s+(?:to|in|into)\s+(?P<to>°?[a-z/]+)", _groups),
    ("unit_convert", r"how\s+many\s+(?P<to>[a-z/]+)\s+(?:are\s+)?(?:in|is)\s+(?P<value>-?[\d,]*\.?\d+)\s*(?P<from>[a-z/]+)", _groups),
    ("calculator", r"(?:calculate|compute|evaluate)\s*:?\s*(?P<expression>.{1,200})", _groups),
    ("calculator", r"(?:" + WHAT_IS + r"|how\s+much\s+is\s+)?(?:the\s+)?(?P<expression>(?:square\s+root|sqrt|[\d(.-]).{1,200}?)\s*=?", _groups),
    # random
    ("generate_id", r"(?:generate|create|make|give\s+me|new)\s+(?:an?\s+)?(?:new\s+|random\s+)*(?:uuid|guid)", _fixed(kind="uuid")),
    ("generate_id", r"(?:generate|create|make|give\s+me)\s+(?:an?\s+)?(?:new\s+|random\s+|strong\s+|secure\s+)*(?:(?P<n1>\d{1,3})[\s-]+char(?:acter)?s?\s+)?password"
                    r"(?:\s+(?:with|of)\s+(?P<n2>\d{1,3})\s+char(?:acter)?s)?",
     lambda m: {"kind": "password", "length": int(m["n1"] or m["n2"] or 20)}),
    # git
    ("git_status", r"(?:run\s+|" + SHOW + r")?git\s+status", _fixed()),
    ("git_branch", r"(?:run\s+|" + SHOW + r")?git\s+branch(?:es)?|" + SHOW + r"(?:the\s+|all\s+|my\s+)?(?:git\s+)?branches"
                   r"|(?:" + WHAT_IS + r"|what\s+|which\s+)(?:the\s+|my\s+)?(?:current\s+)?(?:git\s+)?branch(?:\s+am\s+i\s+on)?", _fixed()),
    ("git_last_commit", r"(?:" + WHAT_IS + r"|" + SHOW + r")?(?:the\s+)?(?:last|latest)\s+(?:git\s+)?commit|git\s+show", _fixed()),
    ("git_log", r"(?:" + SHOW + r")?(?:the\s+)?(?:last|latest|recent)\s+(?:(?P<n>\d{1,3})\s+)?(?:git\s+)?commits", _groups),
    ("git_diff", r"(?:" + SHOW + r")?(?:git\s+diff\s+--(?:staged|cached)|(?:the\s+|my\s+)?staged\s+changes)", _fixed(staged=True)),
    ("git_diff", r"(?:what\s+(?:did\s+i\s+change|(?:has\s+)?changed)|" + SHOW + r"(?:the\s+|my\s+)?(?:uncommitted\s+|unstaged\s+)?changes)", _fixed()),
    # files
    ("file_listing", r"(?:ls|(?:list|show)\s+(?:me\s+)?(?:all\s+)?(?:the\s+)?files(?:\s+in)?)(?:\s+(?:the\s+)?(?:folder\s+|directory\s+)?" + PATH + r"(?:\s+(?:folder|directory))?)?",
     lambda m: {} if (m["path"] or "here").lower() in ("here", "this", "current") else _groups(m)),
    ("file_listing", r"what\s+files\s+are\s+(?:in\s+)?(?:here|this\s+(?:folder|directory))", _fixed()),
    ("read_file", r"(?:cat|read|show|print)\s+(?:me\s+)?(?:the\s+)?(?:contents?\s+of\s+)?(?:the\s+)?(?:file\s+)?" + FILE, _groups),
    ("count_lines", r"(?:how\s+many\s+lines\s+(?:are\s+)?in|count\s+(?:the\s+)?lines\s+in)\s+(?:the\s+)?(?:file\s+)?" + FILE, _groups),
    ("find_files", r"(?:find|locate|where\s+is)\s+(?:the\s+)?(?:files?\s+)(?:named\s+|called\s+)?[\"'`]?(?P<name>[\w.*?-]{2,80})[\"'`]?", _groups),
    ("find_files", r"(?:find|list)\s+(?:all\s+)?(?:the\s+)?(?P<ext>\*?\.\w{1,10})\s+files", lambda m: {"name": "*" + m["ext"].lstrip("*")}),
    ("grep_search", r"grep\s+(?:-\w+\s+)?(?:for\s+)?(?:\"(?P<q>[^\"]+)\"|'(?P<s>[^']+)'|(?P<w>[\w.-]+))(?:\s+(?:in\s+)?" + PATH + r")?",
     lambda m: {"pattern": m["q"] or m["s"] or m["w"], **({"path": m["path"]} if m["path"] else {})}),
    ("grep_search", r"search\s+(?:the\s+|my\s+)?(?:code|codebase|files|project|repo)\s+for\s+[\"'`]?(?P<pattern>[^\"'`]{2,100}?)[\"'`]?", _groups),
    ("grep_search", r"search\s+for\s+(?:the\s+)?function\s+[\"'`]?(?P<pattern>\w+)[\"'`]?", _groups),
    # this computer
    ("disk_usage", r"(?:" + WHAT_IS + r"|" + SHOW + r"|check\s+)?(?:my\s+|the\s+)?(?:free\s+)?disk\s+(?:space|usage)|how\s+much\s+(?:free\s+)?(?:disk\s+)?space\s+(?:is|do\s+i\s+have)\s+(?:left|free)", _fixed()),
    ("system_info", r"(?:" + SHOW + r")?system\s+info(?:rmation)?", _fixed()),
    ("local_ip", WHAT_IS + r"?my\s+(?:local\s+)ip(?:\s+address)?", _fixed()),
    ("port_check", r"what(?:'s|\s+is)\s+(?:running|listening)\s+on\s+port\s+(?P<port>\d{1,5})|(?:check\s+)?port\s+(?P<port2>\d{1,5})(?:\s+in\s+use)?",
     lambda m: {"port": m["port"] or m["port2"]}),
    ("docker_ps", r"docker\s+ps|(?:" + SHOW + r")?(?:the\s+|my\s+)?running\s+(?:docker\s+)?containers|docker\s+status", _fixed()),
    ("tool_help", r"(?:" + SHOW + r")?(?:the\s+|all\s+|your\s+)?(?:available\s+)?tools|what\s+tools\s+do\s+you\s+have", _fixed()),
]
RULES = [(tool, re.compile(pattern, re.I), build) for tool, pattern, build in _RULES]

# Requests that carry their text inline ("count words: ...") or attached
# (--context-file). (tool, instruction regex, arguments, name of the text argument)
_TEXT_RULES: List[Tuple[str, str, Args, str]] = [
    ("text_stats", r"(?:count\s+(?:the\s+)?(?:words|characters)|(?:word|character)\s+count|how\s+many\s+(?:words|characters)(?:\s+are)?)(?:\s+(?:in|of))?(?:\s+(?:this|the\s+text))?", {}, "text"),
    ("extract_items", r"(?:extract|find|list|get)\s+(?:all\s+)?(?:the\s+)?e-?mails?(?:\s+address(?:es)?)?(?:\s+(?:from|in))?(?:\s+(?:this|the\s+text))?", {"kind": "emails"}, "text"),
    ("extract_items", r"(?:extract|find|list|get)\s+(?:all\s+)?(?:the\s+)?(?:urls|links)(?:\s+(?:from|in))?(?:\s+(?:this|the\s+text))?", {"kind": "urls"}, "text"),
    ("json_parse", r"(?:parse|format|pretty[\s-]?print|validate|check)\s+(?:this\s+|the\s+)?json", {}, "raw"),
    ("csv_parse", r"parse\s+(?:this\s+|the\s+)?csv", {}, "raw"),
] + [("text_transform", p, {"action": a}, "text") for p, a in _ACTIONS.items()]
TEXT_RULES = [(t, re.compile(p + r"(?:\s+this)?", re.I), a, k) for t, p, a, k in _TEXT_RULES]


def match_command(task: str, payload: Optional[Args] = None) -> Optional[Tuple[str, Args]]:
    """(tool, arguments) when the request is exactly one a tool can answer."""
    payload = payload or {}
    request = POLITE.sub("", task.strip())

    head, colon, body = request.partition(":")
    if len(head) <= 80:
        for tool, pattern, args, key in TEXT_RULES:
            if pattern.fullmatch(head.strip().rstrip("?.!")):
                text = body.strip() if colon else payload.get(key) or payload.get("context_text")
                return (tool, {**args, key: text}) if text else None

    # An attached document means the question is about the document.
    if len(request) > 250 or payload.get("context_text"):
        return None
    request = request.rstrip("?.! ")
    for tool, pattern, build in RULES:
        m = pattern.fullmatch(request)
        if not m:
            continue
        args = build(m)
        if tool == "calculator":
            explicit = re.match(r"calc|comp|eval", request, re.I)
            if NOT_A_SUM.fullmatch(args["expression"].strip()) and not explicit:
                continue
            if not re.search(r"\D", args["expression"].strip().lstrip("-")):
                continue  # a lone number is not a calculation
        if tool in QUICK_TOOLS:
            try:  # cheap and side-effect free: only claim what we can answer
                QUICK_TOOLS[tool](args)
            except ToolInputError:
                continue
        return tool, args
    return None
